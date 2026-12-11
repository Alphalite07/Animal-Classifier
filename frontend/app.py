"""Dolphin Acoustic Intelligence — acoustic analysis workstation.

Sections: Overview · Acoustic Analysis · Model Evaluation · Dataset Explorer
· System. All benchmark data in this build is simulated and labelled as such;
no real-recording performance is claimed anywhere in the interface.
Classification uses the PyTorch SmallCNN checkpoint when present, otherwise
the RandomForest baseline. Similarity search uses 179-d feature embeddings
(FAISS when available, NumPy cosine otherwise)."""
from __future__ import annotations
import io, json, os, sys
import numpy as np
import soundfile as sf
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from datasets.synthetic import CLASSES, build_dataset, make_clip
from feature_extraction.features import feature_vector, log_mel, spectral_stats, embedding_from_waveform
from preprocessing.audio import preprocess
from search_engine.index import AcousticIndex
from style import (CSS, waveform_fig, spectrogram_fig, confusion_fig, confidence_fig, calibration_fig,
                   leakage_gap_fig, risk_coverage_fig, gradcam_overlay_fig)

SR = 22050
ABSTAIN = 0.55
CFG = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "default.json")))

st.set_page_config(page_title="Dolphin Acoustic Intelligence", layout="wide",
                   page_icon=None, initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- loaders
@st.cache_resource
def load_db():
    X, y, _ = build_dataset(40, seed=7)
    E = np.stack([embedding_from_waveform(x, SR) for x in X])
    meta = [{"label": CLASSES[int(t)], "source": "simulated benchmark", "provenance": "synthetic generator"}
            for t in y]
    return X, y, AcousticIndex().build(E, meta)


@st.cache_resource
def load_sklearn():
    if not os.path.exists("checkpoints/sklearn_baseline.npz"):
        return None
    from sklearn.ensemble import RandomForestClassifier
    X, y, _ = build_dataset(60, seed=42)
    F = np.stack([feature_vector(x, SR) for x in X])
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")
    clf.fit(F, y)
    return clf


def classify(y_wave):
    """Returns (model_name, probabilities). CNN checkpoint preferred."""
    lm = log_mel(y_wave, SR)
    if os.path.exists("checkpoints/small_cnn.pt"):
        try:
            import torch
            from models.cnn import SmallCNN
            m = SmallCNN(len(CLASSES))
            m.load_state_dict(torch.load("checkpoints/small_cnn.pt", map_location="cpu")); m.eval()
            with torch.no_grad():
                logits, _ = m(torch.tensor(lm[None]))
                return "SmallCNN · log-mel", torch.softmax(logits, 1).numpy()[0]
        except Exception as e:
            st.warning(f"SmallCNN checkpoint failed to load ({e}). Using RandomForest baseline.")
    clf = load_sklearn()
    if clf is None:
        return "none", np.full(len(CLASSES), 0.25)
    p = clf.predict_proba([feature_vector(y_wave, SR)])[0]
    full = np.zeros(len(CLASSES))
    for j, c in enumerate(clf.classes_):
        full[c] = p[j]
    return "RandomForest baseline · 179-d features", full


def load_reports():
    out = {}
    for slug, title in [("sklearn_baseline_report", "RandomForest baseline"),
                        ("small_cnn_test_report", "SmallCNN")]:
        p = f"reports/{slug}.json"
        if os.path.exists(p):
            out[title] = json.load(open(p))
    return out


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Dolphin Acoustic Intelligence")
    st.markdown('<span class="sim-badge">SIMULATED BENCHMARK DATA</span>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Pipeline validation only. No real-recording<br>performance is claimed.</p>', unsafe_allow_html=True)
    st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
    page = st.radio("Section", ["Overview", "Acoustic Analysis", "Model Evaluation",
                                "Dataset Explorer", "System"], label_visibility="collapsed")
    st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Research literature: research/<br>Feasibility: docs/FEASIBILITY_REPORT.md</p>', unsafe_allow_html=True)

Xdb, ydb, index = load_db()
reports = load_reports()


# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Overview")
    st.markdown("Acoustic classification and similarity search for dolphin vocalisations "
                "(whistle · click · burst-pulse · ambient/other).")
    st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Benchmark recordings", f"{len(Xdb)}")
    c[1].metric("Classes", str(len(CLASSES)))
    c[2].metric("Sample rate", f"{SR:,} Hz")
    c[3].metric("Clip duration", f"{CFG['audio']['duration_sec']:.1f} s")

    st.markdown("## Dataset status")
    dist = {CLASSES[i]: int((ydb == i).sum()) for i in range(len(CLASSES))}
    st.markdown('<p class="mono">' + " · ".join(f"{k}: {v}" for k, v in dist.items()) + "</p>", unsafe_allow_html=True)
    st.caption("Distribution of the bundled simulated benchmark database (seed 7). "
               "Real recordings are not included; provenance is documented in Dataset Explorer.")

    st.markdown("## Available models")
    rows = []
    cnn_ok = os.path.exists("checkpoints/small_cnn.pt")
    rows.append({"Model": "SmallCNN", "Input": "64-band log-mel", "Status": "trained (simulated)" if cnn_ok else "not trained"})
    rows.append({"Model": "CNN + Transformer", "Input": "64-band log-mel", "Status": "implemented; not benchmarked in this build"})
    rows.append({"Model": "RandomForest baseline", "Input": "179-d feature vector", "Status": "trained (simulated)" if load_sklearn() is not None else "not trained"})
    st.dataframe(rows, width="stretch", hide_index=True)

    if reports:
        st.markdown("## Benchmark summary — simulated data")
        cols = st.columns(len(reports))
        for col, (title, rep) in zip(cols, reports.items()):
            col.metric(f"{title} — accuracy (simulated)", f"{rep['accuracy']:.3f}")
        st.caption("Grouped by recording session. These figures validate the pipeline; "
                   "they are not dolphin classification performance. See Model Evaluation.")


# ---------------------------------------------------------------- Analysis
elif page == "Acoustic Analysis":
    st.title("Acoustic Analysis")
    st.markdown('<span class="sim-badge">SIMULATED SIGNAL</span> unless you upload your own recording.',
                unsafe_allow_html=True)

    mode = st.radio("Source", ["Synthetic example", "Upload WAV"], horizontal=True)
    raw, src_label = None, None
    if mode == "Synthetic example":
        left, right = st.columns([2, 1])
        with left:
            label_pick = st.selectbox("Generating class", CLASSES)
        with right:
            seed_pick = st.number_input("Seed", 0, 9999, 123)
        rng = np.random.default_rng(seed_pick)
        raw = make_clip(label_pick, rng, SR, CFG["audio"]["duration_sec"], session_style=1)
        src_label = f"simulated · {label_pick} · seed {seed_pick}"
    else:
        up = st.file_uploader("WAV recording", type=["wav"], label_visibility="collapsed",
                              help="Resampled to 22,050 Hz on load. Clicks above 11 kHz "
                                   "(Nyquist) are not represented at this rate — see System.")
        if up is not None:
            try:
                data, sr_in = sf.read(io.BytesIO(up.read()))
                if data.ndim > 1: data = data.mean(1)
                from scipy.signal import resample as fr
                n_out = int(round(len(data) * SR / sr_in)) if sr_in else len(data)
                raw = fr(data.astype(np.float32), n_out) if sr_in != SR else data.astype(np.float32)
                src_label = f"uploaded · {up.name} · native {sr_in:,} Hz (Nyquist {sr_in//2:,} Hz) → analysis {SR:,} Hz"
                if sr_in > SR:
                    st.warning(f"Sample-rate truncation: native Nyquist {sr_in//2:,} Hz exceeds analysis "
                               f"Nyquist {SR//2:,} Hz. Energy above {SR//2:,} Hz (including most click "
                               "energy, real clicks peak 20–150 kHz) is discarded by resampling.")
                buf = io.BytesIO(); sf.write(buf, raw, SR, format="WAV"); up.seek(0)
            except Exception as e:
                st.error(f"Could not read this file ({e}). Provide a valid WAV recording.")
                raw = None

    if raw is not None:
        buf = io.BytesIO(); sf.write(buf, raw, SR, format="WAV")
        st.audio(buf.getvalue())
        st.markdown(f'<p class="mono">{src_label} · {len(raw)/SR:.2f} s · {SR:,} Hz · mono</p>', unsafe_allow_html=True)
        st.pyplot(waveform_fig(preprocess(raw, SR), SR))
        if st.button("Analyse", type="primary"):
            wave = preprocess(raw, SR)
            with st.spinner("Running preprocessing, feature extraction and classification…"):
                model_name, probs = classify(wave)
            pred, conf = int(np.argmax(probs)), float(probs.max())
            st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
            res, side = st.columns([3, 2])
            with res:
                lm = log_mel(wave, SR)
                st.pyplot(spectrogram_fig(lm, SR))
                if st.toggle("Grad-CAM saliency overlay", key="gradcam_toggle") and os.path.exists("checkpoints/small_cnn.pt"):
                    try:
                        import torch
                        from models.cnn import SmallCNN
                        from models.gradcam import gradcam_smallcnn
                        mm = SmallCNN(len(CLASSES)); mm.load_state_dict(torch.load("checkpoints/small_cnn.pt", map_location="cpu")); mm.eval()
                        st.pyplot(gradcam_overlay_fig(lm, gradcam_smallcnn(mm, lm)))
                        st.caption("Grad-CAM on SmallCNN (simulated-data checkpoint). Verify attention falls on the vocalisation, not low-frequency noise.")
                    except Exception as e:
                        st.warning(f"Grad-CAM unavailable ({e}).")
                stats = spectral_stats(wave, SR)
                st.markdown("### Spectral statistics")
                scols = st.columns(4)
                scols[0].metric("Peak frequency", f"{stats['peak_freq_hz']:,.0f} Hz")
                scols[1].metric("Spectral centroid", f"{stats['centroid_mean']:,.0f} Hz")
                scols[2].metric("Zero-crossing rate", f"{stats['zcr_mean']:.3f}")
                scols[3].metric("Spectral flatness", f"{stats['flatness_mean']:.3f}")
                st.markdown('<p class="mono">bandwidth '
                            f"{stats['bandwidth_mean']:,.0f} Hz · 85% rolloff {stats['rolloff85_mean']:,.0f} Hz"
                            f" · RMS {stats['rms']:.3f}</p>", unsafe_allow_html=True)
            with side:
                st.markdown("### Classification")
                if conf < ABSTAIN:
                    st.warning("Abstain — maximum class probability is below the 0.55 "
                               "threshold. Report as unknown/other; do not force a label.")
                else:
                    st.markdown(f"**Predicted class:** `{CLASSES[pred]}`")
                st.metric("Classification confidence", f"{conf:.1%}")
                st.caption("Model output probability. Confidence is not biological certainty; "
                           "calibration on simulated data is shown under Model Evaluation.")
                st.markdown("### Class probabilities")
                for i, cn in enumerate(CLASSES):
                    st.progress(float(probs[i]), text=f"{cn} — {probs[i]:.1%}")
                st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
                st.markdown(f'<p class="mono">model: {model_name}<br>preprocessing: resample → band-pass '
                            f"{CFG['audio']['bandpass_hz'][0]}–{CFG['audio']['bandpass_hz'][1]:,} Hz → RMS norm"
                            f" → {CFG['audio']['duration_sec']:.0f} s segment</p>", unsafe_allow_html=True)

            st.markdown("## Similar Recordings")
            filt = st.selectbox("Filter by generating class", ["All"] + CLASSES)
            emb = embedding_from_waveform(wave, SR)
            results = index.search(emb, top_k=10, filters=None if filt == "All" else {"label": filt})
            if not results:
                st.info("No recordings match the current filter.")
            else:
                for rank, r in enumerate(results, 1):
                    a, b, cc = st.columns([1, 2, 5])
                    a.markdown(f'<p class="mono">#{rank}</p>', unsafe_allow_html=True)
                    b.markdown(f"**{r['label']}**")
                    cc.markdown(f'<p class="mono">cosine similarity {r["score"]:.3f}</p>', unsafe_allow_html=True)
                st.caption("Ranked by cosine similarity of 179-d feature embeddings over the "
                           "simulated benchmark database. Production search should use learned "
                           "embeddings from a fine-tuned encoder (see research/).")
    else:
        st.info("Select a synthetic example or upload a WAV recording, then press Analyse.")


# ---------------------------------------------------------------- Evaluation
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    bench = st.radio("Benchmark", ["Simulated", "Real — OpenWhistle"], horizontal=True)
    if bench.startswith("Real"):
        st.markdown("**Real hydrophone audio:** OpenWhistle `review-sample` (CC BY 4.0), "
                    "480 clips (240 whistle / 240 noise), native 96 kHz, 189 recording sessions. "
                    "Session-grouped 5-fold CV. Binary whistle-vs-noise task.")
        rb = json.load(open("reports/real_benchmark.json")) if os.path.exists("reports/real_benchmark.json") else None
        fb = json.load(open("reports/foundation_benchmark.json")) if os.path.exists("reports/foundation_benchmark.json") else None
        ab = json.load(open("reports/real_cnn_ablation.json")) if os.path.exists("reports/real_cnn_ablation.json") else None
        if rb:
            rep = rb["rf_grouped_oof"]
            m = st.columns(5)
            m[0].metric("RF balanced accuracy", f"{rep['balanced_accuracy']:.3f}")
            m[1].metric("RF macro F1", f"{rep['macro_f1']:.3f}")
            m[2].metric("RF ECE", f"{rep['ece']:.3f}")
            m[3].metric("RF Brier", f"{rep['brier_score']:.3f}")
            d = rb["leakage_diagnostic"]
            m[4].metric("Leakage gap (pp)", f"{d['leakage_gap_balanced_pp']:.2f}")
            st.pyplot(leakage_gap_fig(d["grouped"], d["random"],
                                      "RandomForest — grouped vs random CV (real OpenWhistle audio)"))
        if fb and fb.get("status") == "ok":
            st.markdown(f"### Foundation probe — {fb['model_id']}")
            st.markdown(f'<p class="mono">{fb["n_params"]/1e6:.1f}M params · {fb["emb_dim"]}-d embeddings · '
                        f'{fb["latency_per_clip_s"]:.2f} s/clip (CPU)</p>', unsafe_allow_html=True)
            fr_ = fb["grouped_oof"]
            mm = st.columns(4)
            mm[0].metric("Balanced accuracy", f"{fr_['balanced_accuracy']:.3f}")
            mm[1].metric("Macro F1", f"{fr_['macro_f1']:.3f}")
            mm[2].metric("ECE", f"{fr_['ece']:.3f}")
            mm[3].metric("Brier", f"{fr_['brier_score']:.3f}")
            mc = fb.get("mcnemar_vs_rf") or {}
            st.caption(f"McNemar vs RandomForest: p = {mc.get('p_value', float('nan')):.4f} "
                       f"(foundation-only correct {mc.get('a_only_correct')}, RF-only correct {mc.get('b_only_correct')}). "
                       "Lower is significant; here the foundation probe underperforms RF on this small subset — see EXPERIMENTS.md.")
        if ab:
            st.markdown("### SmallCNN ablations (real audio, grouped CV)")
            st.dataframe([{"Configuration": c["config"],
                           "Bal. accuracy": round(c["report"]["balanced_accuracy"], 3),
                           "Macro F1": round(c["report"]["macro_f1"], 3),
                           "ECE": round(c["report"]["ece"], 3)} for c in ab["configs"]],
                         width="stretch", hide_index=True)
            st.caption("Time-roll helps on real audio (+0.037 bal-acc) — reversing the synthetic result (E4). PCEN ≈ neutral here.")
        if os.path.exists("checkpoints/real_rf_oof.npz"):
            d = np.load("checkpoints/real_rf_oof.npz")
            target = st.slider("Target selective risk", 0.01, 0.50, 0.10, 0.01)
            st.pyplot(risk_coverage_fig(d["y"], d["prob"], target_risk=target))
            from evaluation.calibration import threshold_for_risk
            st.markdown(f'<p class="mono">{threshold_for_risk(d["y"], d["prob"], target)}</p>', unsafe_allow_html=True)
        st.stop()
    st.markdown("Grouped by recording session (6 sessions, seed 42). **Simulated data only** — "
                "pipeline validation, not dolphin performance.")
    if os.path.exists("reports/leakage_diagnostic_simulated.json"):
        ld = json.load(open("reports/leakage_diagnostic_simulated.json"))
        st.markdown("### Leakage diagnostic (simulated)")
        st.pyplot(leakage_gap_fig(ld["grouped"], ld["random"], "RandomForest — grouped vs random CV (simulated)"))
    if not reports:
        st.info("No evaluation reports found. Run `python -m training.baseline_sklearn` and "
                "`python -m training.train_cnn`, then `python -m experiments.run_benchmark`.")
    else:
        for title, rep in reports.items():
            st.markdown(f"## {title}")
            m = st.columns(5)
            m[0].metric("Accuracy", f"{rep['accuracy']:.3f}")
            m[1].metric("Macro F1", f"{rep['macro_f1']:.3f}")
            st.caption(f"Macro F1 95% CI [{rep['macro_f1_95ci'][0]:.2f}, {rep['macro_f1_95ci'][1]:.2f}] (bootstrap)")
            m[2].metric("Weighted F1", f"{rep['weighted_f1']:.3f}")
            m[3].metric("Calibration error (ECE)", f"{rep['ece']:.3f}")
            m[4].metric("Abstention coverage", f"{rep['abstention']['coverage']:.1%}")
            a, b = st.columns(2)
            with a: st.pyplot(confusion_fig(rep, CLASSES))
            with b:
                if title.startswith("Small") and os.path.exists("checkpoints/small_cnn_preds.npz"):
                    d = np.load("checkpoints/small_cnn_preds.npz")
                    st.pyplot(confidence_fig(d["y_test"], d["prob_test"]))
                    st.pyplot(calibration_fig(d["y_test"], d["prob_test"]))
                else:
                    st.caption("Confidence/calibration plots available for the SmallCNN report.")
            st.markdown("### Per-class F1")
            st.dataframe([{"Class": c, "F1": round(v, 3), "False-positive rate": round(f, 3)}
                          for c, v, f in zip(CLASSES, rep["per_class_f1"], rep["per_class_fpr"])],
                         width="stretch", hide_index=True)
            st.markdown("### Classification report")
            st.code(rep["classification_report"], language=None)
    st.caption("Note: SmallCNN was retrained with time-roll augmentation motivated by "
               "Murphy et al. (2022); on simulated data test macro-F1 fell to 0.67 "
               "(click F1 0.00). See research/IMPLEMENTATION_DECISIONS.md.")


# ---------------------------------------------------------------- Datasets
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    st.markdown("## Bundled benchmark database")
    st.markdown('<span class="sim-badge">SIMULATED</span>', unsafe_allow_html=True)
    st.markdown("Generated by `datasets/synthetic.py`: physiologically inspired synthetic signals "
                "(FM whistle contours, pulse trains, burst-pulse envelopes) in coloured noise, "
                "grouped into 6 simulated recording sessions. **These are not recordings.** "
                "Use only to validate preprocessing, features, training and search.")
    dist = [{"Class": CLASSES[i], "Recordings": int((ydb == i).sum()),
             "Provenance": "simulated benchmark (seed 7)"} for i in range(len(CLASSES))]
    st.dataframe(dist, width="stretch", hide_index=True)
    st.markdown("## Real-data candidates")
    st.markdown("""
| Dataset | Contents | Access |
|---|---|---|
| Watkins Marine Mammal Sound Database (WHOI / New Bedford Whaling Museum) | ~15,000 annotated clips, >60 species (Sayigh et al. 2016, doi:10.1121/2.0000358) | Academic/personal use; credit required; commercial prohibited |
| Bottlenose trawling-interaction corpus (Di Nardo et al. 2023) | 192 kHz WAV whistles/clicks/pulses (doi:10.1038/s41597-023-02547-8) | Per repository — verify before use |
| NOAA / DOSITS resources | Educational + research audio | Per item |

Ingestion: `python -m datasets.ingest --src <clips_dir>` builds a session-grouped
manifest. Simulated and real recordings are never mixed; provenance is preserved
per record. Full review: `research/DATASET_REVIEW.md`.
""")
    st.markdown("## Pretrained models — verified scope")
    from models.pretrained import PRETRAINED
    st.dataframe([{"Model": v["name"], "Sample rate": f"{v['sr']:,} Hz", "Classes": v["classes"],
                   "Dolphin support": v["dolphin_support"], "Licence": v["license"]}
                  for v in PRETRAINED.values()], width="stretch", hide_index=True)
    st.caption("None of these models was trained to identify dolphins. They are candidate "
               "feature extractors/fine-tuning backbones only; BirdNET targets birds.")


# ---------------------------------------------------------------- System
elif page == "System":
    st.title("System")
    st.markdown("## Configuration")
    st.json(CFG)
    st.markdown("## Processing pipeline")
    st.markdown(f"""
1. Resample to {SR:,} Hz (mono)
2. Band-pass {CFG['audio']['bandpass_hz'][0]} Hz – {CFG['audio']['bandpass_hz'][1]:,} Hz
3. RMS normalisation; fixed {CFG['audio']['duration_sec']:.1f} s segment
4. Log-mel spectrogram ({CFG['features']['n_mels']} mels, FFT {CFG['features']['n_fft']}, hop {CFG['features']['hop_length']})
   — PCEN variant available (`log_mel(mode="pcen")`, Olcay et al. 2025); not the default
5. Classification (SmallCNN checkpoint if present, else RandomForest baseline)
6. Abstention below {ABSTAIN:.2f} maximum class probability
""")
    st.warning("Sampling-rate limitation: at 22,050 Hz, only energy below 11,025 Hz is represented. "
               "Real echolocation clicks peak at 20–150 kHz (Erbe et al. 2017); 48 kHz recovers "
               "~95–98% of bottlenose click detections (Romeu et al. 2021, doi:10.1098/rsos.201598). "
               "Use ≥96 kHz recordings for production click work.")
    st.markdown("## Availability")
    rows = [
        {"Component": "SmallCNN checkpoint", "Status": "present" if os.path.exists("checkpoints/small_cnn.pt") else "absent"},
        {"Component": "RandomForest baseline", "Status": "present" if os.path.exists("checkpoints/sklearn_baseline.npz") else "absent"},
        {"Component": "FAISS index", "Status": "NumPy cosine fallback (identical ranking)"},
        {"Component": "API (FastAPI)", "Status": "api/main.py — `uvicorn api.main:app`"},
        {"Component": "Real recordings ingested", "Status": "none — simulated benchmark only"},
    ]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.markdown("## Method limitations")
    st.markdown("- Species identification is not implemented: single-call species accuracy is "
                "known to be weak (43–49%, Rankin et al. 2017); event-level aggregation would be required.\n"
                "- Whistle ↔ burst-pulse ↔ click form a continuum (Erbe & Wei 2025); boundary clips "
                "may be genuinely ambiguous.\n"
                "- Similarity search currently uses hand-crafted feature embeddings; a fine-tuned "
                "contrastive encoder is the documented upgrade path.")
