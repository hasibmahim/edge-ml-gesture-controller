"""Fine-tune the gesture tree: depth x min_samples_leaf, with repeated cross-validation.

Usage:  python tune.py ../data/live_m1.csv [--repeats 10]

A single 5-fold split on ~100 windows moves by a few points just from how the
windows fall into folds, so every setting is scored on 10 different shuffles
(50 fits) and reported as mean and standard deviation of macro-F1.
Writes results/tuning.csv. The plan's rule picks the deployed depth:
the smallest one within 2 points of the best.
"""

import argparse
import csv
import os

import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import train

DEPTHS = (2, 3, 4, 5, 6, 8)
LEAVES = (1, 2, 3, 5)


def score(X, y, depth, leaf, repeats):
    folds = max(2, min(5, int(min(np.unique(y, return_counts=True)[1]))))
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=0)
    f1s, accs = [], []
    for r in range(repeats):
        pred = np.empty_like(y)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            if k // folds != r:
                continue
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1s.append(f1_score(y, pred, average="macro"))
        accs.append(accuracy_score(y, pred))
    leaves = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, y).get_n_leaves()
    return np.mean(accs), np.mean(f1s), np.std(f1s), leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--results", default=os.path.join(train.HERE, "..", "results"))
    a = ap.parse_args()
    X, y, _ = train.load(a.csv)
    print("%d windows: %s" % (len(y), dict(zip(*np.unique(y, return_counts=True)))))
    rows = []
    for leaf in LEAVES:
        for d in DEPTHS:
            acc, f1, sd, leaves = score(X, y, d, leaf, a.repeats)
            rows.append({"depth": d, "min_leaf": leaf, "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
                         "f1_sd": round(sd, 4), "leaves": leaves})
            print("depth %d  min_leaf %d  acc %.3f  F1 %.3f +- %.3f  %2d leaves" % (d, leaf, acc, f1, sd, leaves))
    best = max(rows, key=lambda r: r["macro_f1"])
    ok = [r for r in rows if r["min_leaf"] == best["min_leaf"] and r["macro_f1"] >= best["macro_f1"] - 0.02]
    pick = min(ok, key=lambda r: r["depth"])
    print("best: depth %d, min_leaf %d (F1 %.3f)" % (best["depth"], best["min_leaf"], best["macro_f1"]))
    print("rule (smallest depth within 2 points): depth %d, min_leaf %d (F1 %.3f)" %
          (pick["depth"], pick["min_leaf"], pick["macro_f1"]))
    with open(os.path.join(a.results, "tuning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
