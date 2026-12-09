"""Train the cloud-side bidirectional GRU on the recorded windows.

The GRU is a different model from the tree on the Pico. It is the "cloud" arm
of the edge-vs-cloud comparison: the Pico sends raw windows, this model labels
them on the PC. It runs on the CPU by default; --device cuda uses a GPU if you
have one.

Usage:
    .venv/bin/python pc/train_gru.py "data/*.csv"
    .venv/bin/python pc/train_gru.py "data/*.csv" --epochs 120 --hidden 32

Writes:
    results/gru_model.pt        checkpoint used by gru_server.py
    results/gru_results.csv     cross-validation summary
    results/gru_per_fold.csv    accuracy for each fold
    results/gru_predictions.csv out-of-fold predictions
    results/confusion_gru.png   if matplotlib is installed

Needs: torch, numpy, scikit-learn (a CPU wheel is enough).
"""

import argparse
import csv
import glob
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PICO = os.path.join(ROOT, "pico")
sys.path[:0] = [PICO, HERE]

import features  # noqa: E402
from gru_model import GestureGRU  # noqa: E402
from muon import Muon  # noqa: E402


def load_windows(paths):
    """Read data/*.csv into X [n, 75, 6], integer y and person groups."""
    X, labels, people = [], [], []
    n = features.WINDOW
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                person, label, values = row[0], row[1], [float(v) for v in row[2:]]
                if len(values) != 6 * n:
                    print("Skipping bad row in", path)
                    continue
                # values are six axes one after another -> [time, axis]
                X.append(np.asarray(values, dtype=np.float32).reshape(6, n).T)
                labels.append(label)
                people.append(person)
    return np.stack(X), np.asarray(labels), np.asarray(people)


def stats(X):
    """Per-channel mean/std over all samples and time."""
    mean = X.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = X.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def normalise(X, mean, std):
    return (X - mean) / std


def augment(batch):
    """Small changes that make 100 windows look more like many."""
    scale = torch.empty(batch.size(0), 1, 1, device=batch.device).uniform_(0.90, 1.10)
    batch = batch * scale
    batch = batch + torch.randn_like(batch) * 0.02
    shift = random.randint(-3, 3)
    return torch.roll(batch, shifts=shift, dims=1)


def train_model(X, y, n_classes, args, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = GestureGRU(n_channels=X.shape[2], hidden=args.hidden,
                       n_classes=n_classes, dropout=args.dropout).to(args.device)

    # Muon for the weight matrices, AdamW for the biases (standard Muon split).
    muon_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    bias_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimisers = [Muon(muon_params, lr=args.muon_lr, momentum=args.muon_momentum,
                       ns_steps=args.ns_steps)]
    if bias_params:
        optimisers.append(torch.optim.AdamW(bias_params, lr=args.lr,
                                            weight_decay=args.weight_decay))

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    if args.class_weights != "none":
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        weights = len(y) / (n_classes * np.maximum(counts, 1.0))
        if args.class_weights == "sqrt":
            weights = np.sqrt(weights)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=args.device),
            label_smoothing=0.05,
        )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=args.batch_size, shuffle=True,
    )

    model.train()
    for _epoch in range(args.epochs):
        for xb, yb in loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            for optimiser in optimisers:
                optimiser.zero_grad()
            loss = loss_fn(model(augment(xb)), yb)
            loss.backward()
            for optimiser in optimisers:
                optimiser.step()
    model.eval()
    return model


def predict(model, X, args):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(args.device))
        return logits.argmax(dim=1).cpu().numpy()


def save_confusion(cm, names, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping", path)
        return
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Cloud GRU, out-of-fold")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(paths, args):
    X, labels, people = load_windows(paths)
    if len(labels) == 0:
        raise SystemExit("No recordings found")

    classes = tuple(features.CLASSES)
    missing = sorted(set(labels.tolist()) - set(classes))
    if missing:
        raise SystemExit("Unknown labels: %s" % missing)
    index = {name: i for i, name in enumerate(classes)}
    y = np.asarray([index[name] for name in labels], dtype=np.int64)

    print("%d recordings, %d people, classes: %s" % (len(y), len(set(people)), list(classes)))
    print("Device:", args.device)

    folds = max(2, min(5, int(np.bincount(y).min())))
    cv = StratifiedKFold(folds, shuffle=True, random_state=0)
    oof = np.zeros(len(y), dtype=np.int64)
    fold_rows = []
    for k, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
        mean, std = stats(X[train_idx])
        Xtr = normalise(X[train_idx], mean, std)
        Xte = normalise(X[test_idx], mean, std)
        model = train_model(Xtr, y[train_idx], len(classes), args, seed=0)
        pred = predict(model, Xte, args)
        oof[test_idx] = pred
        acc = accuracy_score(y[test_idx], pred)
        fold_rows.append({"fold": k, "train": len(train_idx), "test": len(test_idx),
                          "accuracy": round(acc, 4)})
        print("fold %d: accuracy %.3f" % (k, acc))

    acc = accuracy_score(y, oof)
    f1 = f1_score(y, oof, average="macro", zero_division=0)
    print("\nGRU out-of-fold accuracy %.3f, macro-F1 %.3f" % (acc, f1))
    print(classification_report(y, oof, target_names=classes, zero_division=0))
    cm = confusion_matrix(y, oof, labels=range(len(classes)))
    print("confusion matrix (rows=true):")
    print(cm)

    os.makedirs(args.results, exist_ok=True)
    write_csv(os.path.join(args.results, "gru_per_fold.csv"), fold_rows)
    write_csv(os.path.join(args.results, "gru_predictions.csv"), [
        {"person": people[i], "true": labels[i], "pred": classes[oof[i]]}
        for i in range(len(y))
    ])
    save_confusion(cm, classes, os.path.join(args.results, "confusion_gru.png"))

    # Final model: train on every recording, normalise with the full dataset.
    mean, std = stats(X)
    Xall = normalise(X, mean, std)
    model = train_model(Xall, y, len(classes), args, seed=0)

    checkpoint = {
        "state_dict": model.state_dict(),
        "classes": list(classes),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "hidden": args.hidden,
        "dropout": args.dropout,
        "window": features.WINDOW,
        "sample_rate_hz": features.SAMPLE_RATE_HZ,
        "cv_accuracy": float(acc),
        "cv_macro_f1": float(f1),
    }
    model_path = os.path.join(args.results, "gru_model.pt")
    torch.save(checkpoint, model_path)

    params = sum(p.numel() for p in model.parameters())
    write_csv(os.path.join(args.results, "gru_results.csv"), [{
        "model": "bidirectional GRU",
        "params": params,
        "cv_accuracy": round(float(acc), 4),
        "cv_macro_f1": round(float(f1), 4),
        "hidden": args.hidden,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "device": args.device,
        "recordings": len(y),
    }])
    print("\nWrote", model_path, "(%d parameters)" % params)
    return model_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="+", help="data files, e.g. \"data/*.csv\"")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="AdamW learning rate for the biases")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--muon-lr", type=float, default=0.02,
                    help="Muon learning rate for the weight matrices")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--ns-steps", type=int, default=5,
                    help="Newton-Schulz iterations in Muon")
    ap.add_argument("--class-weights", choices=("none", "sqrt", "balanced"), default="none",
                    help="compensate for the rare idle class")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads for training (0 = all cores)")
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; falling back to the CPU.")
        args.device = "cpu"

    threads = args.threads or os.cpu_count() or 1
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        pass  # already started
    print("Using %d CPU threads" % threads)

    paths = [p for pattern in args.csv for p in glob.glob(pattern)]
    if not paths:
        raise SystemExit("No CSV files matched")
    run(paths, args)


if __name__ == "__main__":
    main()
