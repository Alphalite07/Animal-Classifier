"""Grad-CAM for SmallCNN on log-mel input (Phase 4 explainability).

Returns a (n_mels, T) heatmap upsampled to input resolution for overlay.
Biologists can check attention falls on whistle contours / click trains
rather than low-frequency vessel noise.
"""
from __future__ import annotations
import numpy as np


def gradcam_smallcnn(model, logmel: np.ndarray, target_class: int | None = None) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    x = torch.tensor(logmel[None, None], dtype=torch.float32)
    # forward through features manually so the last feature map keeps grad
    h = x
    blocks = list(model.features.children())
    for blk in blocks[:-1]:
        h = blk(h)
    last = blocks[-1](h)
    last.retain_grad()
    pooled = model.pool(last).flatten(1)
    emb = F.relu(model.emb(pooled))
    logits = model.head(emb)
    if target_class is None:
        target_class = int(logits.argmax(1).item())
    logits[0, target_class].backward()
    grad = last.grad
    weights = grad[0].mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * last[0].detach()).sum(0))
    cam = F.interpolate(cam[None, None], size=logmel.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
