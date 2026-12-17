"""Export SmallCNN to ONNX (FP32 + optional INT8 dynamic quantization) & benchmark CPU speed.

Usage:
  python scripts/export_onnx.py \
      --checkpoint checkpoints/small_cnn.pt \
      --out checkpoints/small_cnn.onnx \
      [--quantize int8] [--opset 17] [--temperature 1.0] \
      [--benchmark reports/onnx_benchmark.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.synthetic import CLASSES
from models.onnx_runtime import OnnxAcousticClassifier, sha256_file


def export_small_cnn(
    checkpoint_path: str | None,
    out_path: str,
    *,
    opset: int = 17,
    n_classes: int = len(CLASSES),
    n_mels: int = 64,
    emb_dim: int = 256,
    temperature: float = 1.0,
    classes: list[str] | None = None,
    quantize: str | None = None,
    verify_tol: float = 1e-4,
) -> dict[str, Any]:
    """Export SmallCNN to ONNX, verify FP32 numerical parity, and optionally quantize INT8."""
    import torch
    from models.cnn import SmallCNN

    torch.manual_seed(42)
    model = SmallCNN(n_classes=n_classes, n_mels=n_mels, emb_dim=emb_dim)
    if checkpoint_path and os.path.isfile(checkpoint_path):
        sd = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(sd)
    model.eval()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    dummy = torch.randn(1, n_mels, 87, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["log_mel"],
        "output_names": ["logits", "embedding"],
        "dynamic_axes": {
            "log_mel": {0: "batch", 2: "time"},
            "logits": {0: "batch"},
            "embedding": {0: "batch"},
        },
        "do_constant_folding": True,
    }
    # Use legacy TorchScript ONNX exporter when available so opset=17 and dynamic_axes
    # serialize into a single self-contained .onnx file without external .data sidecars.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(model, (dummy,), out_path, dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, (dummy,), out_path, **export_kwargs)

    # Automated numerical parity check across multiple dynamic (batch, time) shapes
    ort_fp32 = OnnxAcousticClassifier(out_path)
    rng = np.random.default_rng(42)
    max_abs_diff = 0.0
    max_emb_diff = 0.0
    for shape in [(1, n_mels, 87), (4, n_mels, 120), (2, n_mels, 48)]:
        arr = rng.standard_normal(shape).astype(np.float32)
        with torch.no_grad():
            pt_logits, pt_emb = model(torch.from_numpy(arr))
        ort_logits, ort_emb = ort_fp32.predict_logmel(arr)
        diff_l = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
        max_abs_diff = max(max_abs_diff, diff_l)
        if ort_emb is not None:
            diff_e = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))
            max_emb_diff = max(max_emb_diff, diff_e)

    if max_abs_diff >= verify_tol:
        raise AssertionError(
            f"ONNX FP32 parity check failed: max_abs_diff={max_abs_diff:.6e} >= {verify_tol}"
        )

    fp32_sha = sha256_file(out_path)
    meta = {
        "model": "SmallCNN",
        "format": "onnx-fp32",
        "quantized": False,
        "opset_version": opset,
        "input_name": "log_mel",
        "output_names": ["logits", "embedding"],
        "input_shape": ["batch", n_mels, "time"],
        "n_mels": n_mels,
        "emb_dim": emb_dim,
        "sample_rate": 22050,
        "classes": list(classes or CLASSES[:n_classes]),
        "temperature": float(temperature),
        "sha256": fp32_sha,
        "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 4),
        "max_abs_diff_fp32": float(max_abs_diff),
        "max_emb_diff_fp32": float(max_emb_diff),
        "source_checkpoint": checkpoint_path,
    }
    meta_path = f"{out_path}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    result: dict[str, Any] = {
        "fp32_path": os.path.abspath(out_path),
        "fp32_meta": os.path.abspath(meta_path),
        "max_abs_diff_fp32": max_abs_diff,
        "fp32_size_mb": meta["size_mb"],
    }

    if quantize == "int8":
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization import onnx_quantizer as _oq

        stem, ext = os.path.splitext(out_path)
        int8_path = f"{stem}_int8{ext}"
        try:
            quantize_dynamic(
                model_input=out_path,
                model_output=int8_path,
                weight_type=QuantType.QUInt8,
            )
        except Exception as exc:
            if "external data path could not be canonicalized" not in str(exc):
                raise
            # In-memory shape inference fallback for models < 2 GB when Windows
            # filesystem canonicalization rejects external-data temp paths.
            orig_fn = _oq.save_and_reload_model_with_shape_infer
            _oq.save_and_reload_model_with_shape_infer = (
                lambda m: onnx.shape_inference.infer_shapes(m)
            )
            try:
                quantize_dynamic(
                    model_input=out_path,
                    model_output=int8_path,
                    weight_type=QuantType.QUInt8,
                )
            finally:
                _oq.save_and_reload_model_with_shape_infer = orig_fn
        # Smoke-check INT8 session and measure logit delta vs PyTorch
        ort_int8 = OnnxAcousticClassifier(int8_path)
        arr = rng.standard_normal((2, n_mels, 87)).astype(np.float32)
        with torch.no_grad():
            pt_logits, _ = model(torch.from_numpy(arr))
        int8_logits, _ = ort_int8.predict_logmel(arr)
        int8_diff = float(np.max(np.abs(pt_logits.numpy() - int8_logits)))

        int8_meta = {
            **meta,
            "format": "onnx-int8-dynamic",
            "quantized": True,
            "sha256": sha256_file(int8_path),
            "size_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 4),
            "max_abs_diff_vs_fp32": float(int8_diff),
        }
        int8_meta_path = f"{int8_path}.meta.json"
        with open(int8_meta_path, "w", encoding="utf-8") as fh:
            json.dump(int8_meta, fh, indent=2)

        result["int8_path"] = os.path.abspath(int8_path)
        result["int8_meta"] = os.path.abspath(int8_meta_path)
        result["int8_size_mb"] = int8_meta["size_mb"]
        result["max_abs_diff_int8"] = int8_diff

    return result


def benchmark_runtimes(
    checkpoint_path: str | None,
    fp32_path: str,
    int8_path: str | None = None,
    *,
    n_mels: int = 64,
    time_frames: int = 87,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, Any]:
    """Real CPU latency benchmark: PyTorch FP32 vs ONNX FP32 vs ONNX INT8."""
    import torch
    from models.cnn import SmallCNN

    model = SmallCNN(len(CLASSES), n_mels=n_mels)
    if checkpoint_path and os.path.isfile(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    ort_fp32 = OnnxAcousticClassifier(fp32_path)
    ort_int8 = OnnxAcousticClassifier(int8_path) if (int8_path and os.path.isfile(int8_path)) else None

    rng = np.random.default_rng(7)
    results: dict[str, Any] = {
        "model": "SmallCNN",
        "input_window_shape": [n_mels, time_frames],
        "warmup_iters": warmup,
        "bench_iters": iters,
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "model_size_mb": {
            "pytorch_fp32": round(os.path.getsize(checkpoint_path) / (1024 * 1024), 4)
            if (checkpoint_path and os.path.isfile(checkpoint_path))
            else None,
            "onnx_fp32": round(os.path.getsize(fp32_path) / (1024 * 1024), 4),
            "onnx_int8": round(os.path.getsize(int8_path) / (1024 * 1024), 4)
            if (int8_path and os.path.isfile(int8_path))
            else None,
        },
        "batches": {},
    }

    for bs in (1, 16):
        x_np = rng.standard_normal((bs, n_mels, time_frames)).astype(np.float32)
        x_pt = torch.from_numpy(x_np)
        n_run = iters if bs == 1 else max(15, iters // 2)

        # PyTorch FP32
        with torch.no_grad():
            for _ in range(warmup):
                model(x_pt)
            t0 = time.perf_counter()
            for _ in range(n_run):
                model(x_pt)
            pt_s = time.perf_counter() - t0
        pt_ms = (pt_s / (n_run * bs)) * 1000.0

        # ONNX FP32
        for _ in range(warmup):
            ort_fp32.predict_logmel(x_np)
        t0 = time.perf_counter()
        for _ in range(n_run):
            ort_fp32.predict_logmel(x_np)
        ort32_s = time.perf_counter() - t0
        ort32_ms = (ort32_s / (n_run * bs)) * 1000.0

        entry: dict[str, Any] = {
            "pytorch_fp32": {
                "ms_per_window": round(pt_ms, 3),
                "windows_per_sec": round(1000.0 / pt_ms, 2),
            },
            "onnx_fp32": {
                "ms_per_window": round(ort32_ms, 3),
                "windows_per_sec": round(1000.0 / ort32_ms, 2),
                "speedup_vs_pytorch": round(pt_ms / ort32_ms, 2),
            },
        }

        if ort_int8 is not None:
            for _ in range(warmup):
                ort_int8.predict_logmel(x_np)
            t0 = time.perf_counter()
            for _ in range(n_run):
                ort_int8.predict_logmel(x_np)
            ort8_s = time.perf_counter() - t0
            ort8_ms = (ort8_s / (n_run * bs)) * 1000.0
            entry["onnx_int8"] = {
                "ms_per_window": round(ort8_ms, 3),
                "windows_per_sec": round(1000.0 / ort8_ms, 2),
                "speedup_vs_pytorch": round(pt_ms / ort8_ms, 2),
            }

        results["batches"][f"batch_{bs}"] = entry

    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export SmallCNN to ONNX (FP32/INT8) and benchmark CPU speed")
    ap.add_argument("--checkpoint", default="checkpoints/small_cnn.pt", help="Path to SmallCNN .pt weights")
    ap.add_argument("--out", default="checkpoints/small_cnn.onnx", help="Output .onnx path")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    ap.add_argument("--temperature", type=float, default=1.0, help="Calibration temperature T")
    ap.add_argument("--quantize", choices=["int8"], default=None, help="Optional dynamic INT8 quantization")
    ap.add_argument("--benchmark", default=None, help="Write real CPU benchmark JSON to this path")
    args = ap.parse_args(argv)

    ckpt = args.checkpoint if os.path.isfile(args.checkpoint) else None
    res = export_small_cnn(
        ckpt,
        args.out,
        opset=args.opset,
        temperature=args.temperature,
        quantize=args.quantize,
    )
    print(
        f"exported FP32 ONNX -> {res['fp32_path']} ({res['fp32_size_mb']} MB, "
        f"max_abs_diff={res['max_abs_diff_fp32']:.2e})"
    )
    if "int8_path" in res:
        print(
            f"exported INT8 ONNX -> {res['int8_path']} ({res['int8_size_mb']} MB, "
            f"max_abs_diff={res['max_abs_diff_int8']:.2e})"
        )

    if args.benchmark:
        bench = benchmark_runtimes(ckpt, res["fp32_path"], res.get("int8_path"))
        bench["fp32_max_abs_diff"] = res["max_abs_diff_fp32"]
        if "max_abs_diff_int8" in res:
            bench["int8_max_abs_diff"] = res["max_abs_diff_int8"]
        os.makedirs(os.path.dirname(os.path.abspath(args.benchmark)), exist_ok=True)
        with open(args.benchmark, "w", encoding="utf-8") as fh:
            json.dump(bench, fh, indent=2)
        print(f"wrote benchmark -> {args.benchmark}")
        for bname, bstats in bench["batches"].items():
            pt = bstats["pytorch_fp32"]["ms_per_window"]
            o32 = bstats["onnx_fp32"]["ms_per_window"]
            sp32 = bstats["onnx_fp32"]["speedup_vs_pytorch"]
            msg = f"  {bname}: PyTorch={pt:.2f} ms/win | ONNX FP32={o32:.2f} ms/win ({sp32:.2f}x)"
            if "onnx_int8" in bstats:
                o8 = bstats["onnx_int8"]["ms_per_window"]
                sp8 = bstats["onnx_int8"]["speedup_vs_pytorch"]
                msg += f" | ONNX INT8={o8:.2f} ms/win ({sp8:.2f}x)"
            print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
