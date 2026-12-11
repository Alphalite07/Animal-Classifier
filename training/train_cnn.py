"""Train SmallCNN / CNNTransformer on log-mel features with grouped splits,
class weighting, mixup, SpecAugment, focal-loss option, early stopping.
Saves checkpoints + a metrics JSON. Falls back gracefully without torch."""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feature_extraction.features import log_mel
from datasets.synthetic import CLASSES, build_dataset


def to_logmel(X, sr=22050):
    return np.stack([log_mel(x, sr) for x in X]).astype(np.float32)


def grouped_split(X, y, groups, seed=42, test_frac=0.25, val_frac=0.2):
    """Split by whole sessions (groups) — no session appears in two partitions."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups); rng.shuffle(uniq)
    n_test = max(1, int(len(uniq) * test_frac)); n_val = max(1, int(len(uniq) * val_frac))
    test_g, val_g = set(uniq[:n_test]), set(uniq[n_test:n_test + n_val])
    tr = np.array([g not in test_g and g not in val_g for g in groups])
    va = np.array([g in val_g for g in groups]); te = np.array([g in test_g for g in groups])
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te]), (tr, va, te)


def spec_augment(x, rng):
    x = x.copy()
    # frequency mask
    f0 = rng.integers(0, max(1, x.shape[0] - 8)); fw = rng.integers(2, 10)
    x[f0:f0 + fw, :] = 0
    # time mask
    t0 = rng.integers(0, max(1, x.shape[1] - 10)); tw = rng.integers(2, 15)
    x[:, t0:t0 + tw] = 0
    return x


def train(model_name="small_cnn", epochs=25, seed=42, out_dir="checkpoints",
          X=None, y=None, groups=None, sr=22050, mixup_alpha=0.2, use_focal=False):
    import torch
    import torch.nn as nn
    from models.cnn import SmallCNN, CNNTransformer
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if X is None:
        X, y, groups = build_dataset(60, sr=sr, seed=seed)
    F = to_logmel(X, sr)
    (Ftr, ytr), (Fva, yva), (Fte, yte), _ = grouped_split(F, y, groups, seed)
    print(f"split train={len(ytr)} val={len(yva)} test={len(yte)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (CNNTransformer(len(CLASSES)) if model_name == "cnn_transformer"
             else SmallCNN(len(CLASSES))).to(device)

    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
    class_weight = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(counts, 1)),
                                dtype=torch.float32).to(device)

    def loss_fn(logits, target):
        if use_focal:
            ce = nn.functional.cross_entropy(logits, target, weight=class_weight, reduction="none")
            p = torch.softmax(logits, 1).gather(1, target.unsqueeze(1)).squeeze(1)
            return (((1 - p) ** 2) * ce).mean()
        return nn.functional.cross_entropy(logits, target, weight=class_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    best_val, patience = -1, 0
    os.makedirs(out_dir, exist_ok=True)

    def evaluate(Fx, yx):
        model.eval(); preds, probs = [], []
        with torch.no_grad():
            for i in range(0, len(yx), 64):
                xb = torch.tensor(Fx[i:i + 64]).to(device)
                logits, _ = model(xb)
                p = torch.softmax(logits, 1).cpu().numpy()
                probs.append(p); preds.append(p.argmax(1))
        return np.concatenate(preds), np.concatenate(probs)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            xb = np.stack([np.roll(spec_augment(Ftr[j], rng), shift=int(rng.integers(-8, 9)), axis=1)
                           for j in idx])  # time-roll: vocalisation onset position is arbitrary
            yb = ytr[idx]
            if mixup_alpha > 0 and rng.random() < 0.5:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                p2 = rng.permutation(len(idx))
                xb = (lam * xb + (1 - lam) * xb[p2]).astype(np.float32)
                xb_t = torch.tensor(xb).to(device)
                logits, _ = model(xb_t)
                loss = lam * loss_fn(logits, torch.tensor(yb).to(device)) + \
                       (1 - lam) * loss_fn(logits, torch.tensor(yb[p2]).to(device))
            else:
                logits, _ = model(torch.tensor(xb).to(device))
                loss = loss_fn(logits, torch.tensor(yb).to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        vpred, _ = evaluate(Fva, yva)
        vacc = float((vpred == yva).mean())
        sched.step(1 - vacc)
        print(f"epoch {ep+1}/{epochs} loss={tot:.3f} val_acc={vacc:.3f}")
        if vacc > best_val:
            best_val, patience = vacc, 0
            torch.save(model.state_dict(), os.path.join(out_dir, f"{model_name}.pt"))
        else:
            patience += 1
            if patience >= 6:
                print("early stopping"); break

    model.load_state_dict(torch.load(os.path.join(out_dir, f"{model_name}.pt"), map_location=device))
    tpred, tprob = evaluate(Fte, yte)
    vpred, vprob = evaluate(Fva, yva)
    meta = {"model": model_name, "seed": seed, "classes": CLASSES,
            "best_val_acc": best_val, "n_train": int(len(ytr)),
            "n_val": int(len(yva)), "n_test": int(len(yte))}
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/{model_name}_metrics.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    # persist predictions for evaluation module
    np.savez(os.path.join(out_dir, f"{model_name}_preds.npz"),
             y_test=yte, pred_test=tpred, prob_test=tprob,
             y_val=yva, pred_val=vpred, prob_val=vprob)
    print("test_acc=", float((tpred == yte).mean()))
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small_cnn", choices=["small_cnn", "cnn_transformer"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--focal", action="store_true")
    a = ap.parse_args()
    print(train(a.model, a.epochs, a.seed, use_focal=a.focal))
