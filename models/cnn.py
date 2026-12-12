"""PyTorch models: small custom CNN on log-mel (runs on CPU), ResNet-style
option, and a CNN+Transformer hybrid. All take (B, n_mels, T) log-mel input
and expose `embedding()` (penultimate, L2-normalisable) for search."""
from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required to instantiate SmallCNN")


class SmallCNN(nn.Module if torch else object):
    """4-block CNN (~1.2M params) — fast to train on CPU, good baseline."""
    def __init__(self, n_classes: int, n_mels: int = 64, emb_dim: int = 256, dropout: float = 0.3):
        _require_torch()
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout(dropout))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.emb = nn.Linear(256, emb_dim)
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        h = self.features(x.unsqueeze(1) if x.dim() == 3 else x)
        h = self.pool(h).flatten(1)
        e = F.relu(self.emb(h))
        return self.head(e), e

    def embedding(self, x):
        _, e = self.forward(x)
        return F.normalize(e, dim=1)


class CNNTransformer(nn.Module if torch else object):
    """CNN front-end + Transformer encoder over time — the hybrid requested
    in the spec, small enough for CPU experiments."""
    def __init__(self, n_classes: int, n_mels: int = 64, emb_dim: int = 256, dropout: float = 0.2):
        _require_torch()
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d((2, 2)),
            nn.Conv2d(128, emb_dim, 3, padding=1), nn.BatchNorm2d(emb_dim), nn.ReLU(inplace=True))
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=4, dim_feedforward=emb_dim * 2,
                                           dropout=dropout, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        h = self.cnn(x.unsqueeze(1) if x.dim() == 3 else x)          # (B,C,F,T')
        h = h.mean(dim=2).transpose(1, 2)                              # (B,T',C)
        e = self.tr(h).mean(dim=1)
        return self.head(e), e

    def embedding(self, x):
        _, e = self.forward(x)
        return F.normalize(e, dim=1)


def available() -> bool:
    return torch is not None
