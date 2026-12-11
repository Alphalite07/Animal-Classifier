"""Pretrained-model registry — verified facts only (see FEASIBILITY_REPORT.md).

CRITICAL: none of these models was trained to identify dolphins. They are
general AudioSet (YouTube, mostly airborne/human sounds) models. Use them as
feature extractors / baselines and fine-tune; never report their raw
AudioSet outputs as dolphin classifications. BirdNET targets birds.

Loading is lazy and optional: each entry records what to download and the
licence so a run is auditable.
"""
from __future__ import annotations

PRETRAINED = {
    "yamanet": {
        "name": "YAMNet (MobileNetV1)", "sr": 16000, "classes": 521,
        "trained_on": "AudioSet (2M YouTube clips, airborne/general sounds)",
        "dolphin_support": "None — no dolphin/underwater classes. Feature extractor only.",
        "license": "Apache-2.0 (code+weights); class map CC BY-SA 4.0",
        "source": "https://huggingface.co/rostrumstudios/yamnet (ONNX mirror)",
        "embedding_dim": 1024,
    },
    "panns_cnn14": {
        "name": "PANNs CNN14", "sr": 32000, "classes": 527,
        "trained_on": "AudioSet",
        "dolphin_support": "None directly; strong general embedding (2048-d penultimate).",
        "license": "Weights CC-BY 4.0 (Zenodo 3987831); code MIT/Apache-2.0",
        "source": "https://zenodo.org/records/3987831",
        "embedding_dim": 2048,
    },
    "beats": {
        "name": "BEATs (iter3+, AST-style transformer)", "sr": 16000, "classes": 527,
        "trained_on": "AudioSet (self-supervised tokenizer + fine-tune), AudioSet mAP ~0.505 reported",
        "dolphin_support": "None directly; candidate embedding backbone for fine-tuning.",
        "license": "MIT (microsoft/unilm code); checkpoint terms per repo",
        "source": "https://github.com/microsoft/unilm/tree/master/beats",
        "embedding_dim": 768,
    },
    "clap": {
        "name": "LAION-CLAP (HTSAT+RoBERTa)", "sr": 48000, "classes": None,
        "trained_on": "Large web audio-text pairs (mostly airborne/general)",
        "dolphin_support": "UNVERIFIED for underwater acoustics — text queries like 'dolphin whistle' "
                           "must be validated on held-out real data before any claim. Audio-audio "
                           "similarity is the safer use.",
        "license": "MIT (LAION-CLAP code); weights per HF repo",
        "source": "https://huggingface.co/lukewys/laion_clap",
        "embedding_dim": 512,
    },
    "ast": {
        "name": "Audio Spectrogram Transformer", "sr": 16000, "classes": 527,
        "trained_on": "AudioSet supervised",
        "dolphin_support": "None directly; fine-tune candidate.",
        "license": "MIT (HF transformers implementation)",
        "source": "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593",
        "embedding_dim": 768,
    },
    "birdnet": {
        "name": "BirdNET", "sr": 48000, "classes": 6000,
        "trained_on": "Bird vocalisations (Xeno-canto)",
        "dolphin_support": "None — birds only. Listed per spec as an experimental "
                           "baseline/feature reference, NOT a dolphin classifier.",
        "license": "Apache-2.0 (BirdNET Analyzer)",
        "source": "https://github.com/kahst/BirdNET-Analyzer",
        "embedding_dim": 1024,
    },
}


def report() -> str:
    lines = []
    for k, v in PRETRAINED.items():
        lines.append(f"- **{v['name']}** [{k}] sr={v['sr']} classes={v['classes']} "
                     f"emb={v['embedding_dim']}d\n  trained: {v['trained_on']}\n"
                     f"  dolphin: {v['dolphin_support']}\n  licence: {v['license']}\n  src: {v['source']}")
    return "\n".join(lines)
