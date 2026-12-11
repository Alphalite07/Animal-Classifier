"""Frozen foundation-model embedding extractor + linear probe (Phase 2).

Tries, in order (each verified on the Hub):
1. dolphinteam/AVES-OpenWhistle-Stage-2-320-100pct (HuBERT/AVES, MIT)
2. dolphinteam/OpenWhistle-Wav2Vec2.0-10pct
3. facebook/wav2vec2-base-960h (fallback)
4. MIT/ast-finetuned-audioset-10-10-0.4593 (fallback, needs mel input)

Embeddings are the backbone's last hidden state mean-pooled. The probe
(LogisticRegression, C=1.0) is fitted INSIDE each CV fold only.
Everything is lazy: importing this module never downloads anything.
"""
from __future__ import annotations
import time
import numpy as np

CANDIDATES = [
    "dolphinteam/AVES-OpenWhistle-Stage-2-320-100pct",
    "dolphinteam/OpenWhistle-Wav2Vec2.0-10pct",
    "facebook/wav2vec2-base-960h",
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    "MIT/ast-finetuned-audioset-10-10-0.4593".replace("10-10-0.4593", "10-10-0.4593"),
]


class FoundationExtractor:
    def __init__(self, model_id: str | None = None):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.kind = None
        self.latency_per_clip_s = None
        self.n_params = None
        self.emb_dim = None
        self.load_errors = []

    def load(self):
        from transformers import AutoModel, AutoFeatureExtractor, Wav2Vec2Model, ASTModel, AutoConfig
        import torch
        ids = [self.model_id] if self.model_id else CANDIDATES
        for mid in ids:
            try:
                cfg = AutoConfig.from_pretrained(mid)
                self.kind = "ast" if "ast" in mid.lower() else "wav2vec2"
                cls = ASTModel if self.kind == "ast" else Wav2Vec2Model
                self.model = cls.from_pretrained(mid).eval()
                self.processor = AutoFeatureExtractor.from_pretrained(mid)
                self.model_id = mid
                self.n_params = int(sum(p.numel() for p in self.model.parameters()))
                self.emb_dim = int(cfg.hidden_size)
                print(f"[foundation] loaded {mid} kind={self.kind} params={self.n_params/1e6:.1f}M dim={self.emb_dim}")
                return True
            except Exception as e:
                self.load_errors.append(f"{mid}: {type(e).__name__}: {str(e)[:160]}")
                print(f"[foundation] failed {mid}: {e}")
                continue
        return False

    def embed(self, waveforms: list[np.ndarray], sr: int) -> np.ndarray:
        import torch
        target_sr = int(getattr(self.processor, "sampling_rate", sr))
        if target_sr != sr:  # backbone expects its own SR (e.g. AVES 44.1k): resample, log it
            from scipy.signal import resample as fr
            waveforms = [fr(np.asarray(w, dtype=np.float32),
                            int(round(len(w) * target_sr / sr))) for w in waveforms]
            sr = target_sr
        t0 = time.time()
        outs = []
        with torch.no_grad():
            for w in waveforms:
                if self.kind == "ast":
                    inp = self.processor(w, sampling_rate=sr, return_tensors="pt")
                    out = self.model(**inp).pooler_output
                else:
                    inp = self.processor(w, sampling_rate=sr, return_tensors="pt")
                    out = self.model(**inp).last_hidden_state.mean(dim=1)
                outs.append(out.numpy()[0])
        self.latency_per_clip_s = (time.time() - t0) / max(1, len(waveforms))
        return np.stack(outs).astype(np.float32)


def probe_cv(emb: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
    """Out-of-fold probabilities from a per-fold LogisticRegression probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros((len(y), len(np.unique(y))))
    for tr, te in folds:
        sc = StandardScaler().fit(emb[tr])
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(emb[tr]), y[tr])
        p = clf.predict_proba(sc.transform(emb[te]))
        for j, c in enumerate(clf.classes_):
            oof[te, c] = p[:, j]
    return oof
