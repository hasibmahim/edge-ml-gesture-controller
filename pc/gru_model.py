"""The small bidirectional GRU we compare the tree against (reference only).

It sees one window as 75 time steps with 6 channels (ax, ay, az, gx, gy, gz).
We kept it tiny on purpose, so it trains on a CPU in seconds. train_gru.py
trains it and writes the checkpoint; GRUClassifier below loads it again.

Checkpoint contents:
    state_dict, classes, mean, std, hidden, dropout, window, sample_rate_hz
"""

import torch
import torch.nn as nn


class GestureGRU(nn.Module):
    def __init__(self, n_channels=6, hidden=32, n_classes=5, dropout=0.2):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(n_channels, hidden, num_layers=1, batch_first=True,
                          bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        # x: [batch, time, channels]
        out, _ = self.gru(x)
        # last state of the forward direction + last state of the backward one
        h = torch.cat((out[:, -1, :self.hidden], out[:, 0, self.hidden:]), dim=1)
        return self.fc(self.drop(h))


class GRUClassifier:
    """Load a checkpoint and classify 6 x 75 windows on the CPU."""

    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.classes = tuple(ckpt["classes"])
        self.window = int(ckpt.get("window", 75))
        self.mean = torch.tensor(ckpt["mean"], dtype=torch.float32, device=self.device)
        self.std = torch.tensor(ckpt["std"], dtype=torch.float32, device=self.device)
        self.model = GestureGRU(
            n_channels=len(self.mean),
            hidden=int(ckpt.get("hidden", 32)),
            n_classes=len(self.classes),
            dropout=float(ckpt.get("dropout", 0.2)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict_window(self, window):
        """window: 6 equal-length lists (ax, ay, az, gx, gy, gz). Returns (label, confidence)."""
        x = torch.tensor(window, dtype=torch.float32, device=self.device).T
        x = ((x - self.mean) / self.std).unsqueeze(0)  # [1, time, channels]
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
        return self.classes[int(idx)], float(conf)

    def probabilities(self, window):
        """Return {label: probability} for a window."""
        x = torch.tensor(window, dtype=torch.float32, device=self.device).T
        x = ((x - self.mean) / self.std).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0].tolist()
        return dict(zip(self.classes, probs))
