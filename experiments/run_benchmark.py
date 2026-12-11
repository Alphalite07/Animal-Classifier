"""Runs sklearn baseline + SmallCNN, evaluates both with full_report(),
and writes reports/BENCHMARK.md comparing them. All numbers are on
SIMULATED benchmark data — the report says so explicitly."""
from __future__ import annotations
import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.synthetic import CLASSES
from evaluation.metrics import full_report


def main():
    rows = []
    if os.path.exists("reports/sklearn_baseline_report.json"):
        r = json.load(open("reports/sklearn_baseline_report.json"))
        rows.append(("RandomForest baseline (179-d features)", r))
    for name, title in [("small_cnn", "SmallCNN (log-mel)")]:
        p = f"checkpoints/{name}_preds.npz"
        if os.path.exists(p):
            d = np.load(p)
            rep = full_report(d["y_test"], d["prob_test"], CLASSES)
            json.dump(rep, open(f"reports/{name}_report.json", "w"), indent=2)
            rows.append((title, rep))

    lines = ["# Benchmark report — SIMULATED data only\n",
             "> ⚠️ All signals in this benchmark are **synthetic** (see `datasets/synthetic.py`). "
             "These numbers validate the pipeline; they are **not** dolphin performance and must "
             "never be quoted as such. Re-run on ingested Watkins/NOAA data for scientific claims.\n",
             "| Model | Accuracy | Macro F1 [95% CI] | Weighted F1 | ECE | Coverage@0.55 | Acc. when answered |",
             "|---|---|---|---|---|---|---|"]
    for title, r in rows:
        ci = r.get("macro_f1_95ci", [float("nan")] * 2)
        ab = r.get("abstention", {})
        lines.append(f"| {title} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
                     f"| {r['weighted_f1']:.3f} | {r['ece']:.3f} | {ab.get('coverage', float('nan')):.3f} "
                     f"| {ab.get('accuracy_when_answered') or 0:.3f} |")
    lines += ["\n## Per-class F1\n"]
    for title, r in rows:
        lines.append(f"- **{title}**: " + ", ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, r["per_class_f1"])))
    lines += ["\n## Protocol", "Grouped split by recording session (6 sessions), seed 42, "
              "abstention threshold 0.55. See docs/FEASIBILITY_REPORT.md for the real-data protocol."]
    os.makedirs("reports", exist_ok=True)
    open("reports/BENCHMARK.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
