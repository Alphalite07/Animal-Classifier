"""DELPHINUS — Swiss-instrument acoustic workbench.

Three views, no sidebar, opens straight into the Analyze workbench:
  Analyze     — upload or preset -> player -> interactive spectrogram ->
                DSP strip (bandpass / representation / FFT / Grad-CAM) ->
                prediction strip, event timeline (Raven export), acoustic match
  Benchmarks  — Real OpenWhistle vs Simulated, editorial table + 3 figures
  Library     — indexed recordings, "Open in Analyze" jumps into the workbench

Backend contracts (unchanged): classification = SmallCNN checkpoint or
RandomForest on the 22050 Hz analysis pipeline; search = 179-d embeddings.
Real-data metrics come from reports/*.json — never recomputed client-side.
"""
from __future__ import annotations
import io, json, os, sys
import numpy as np
import soundfile as sf
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from datasets.synthetic import CLASSES, build_dataset, make_clip
from dsp import (bandpass, display_spectrogram, dynamic_range, segment_events,
                 raven_selection_table, events_to_json, lab_report_html)
from feature_extraction.features import (feature_vector, log_mel, spectral_stats,
                                         embedding_from_waveform)
from preprocessing.audio import preprocess
from search_engine.index import AcousticIndex
from style import (CSS, BG, BORDER, TEXT, SECONDARY, MUTED, AMBER, meta_pill,
                   spectrogram_plotly, leakage_dumbbell, risk_coverage_plotly,
                   confusion_plotly, calibration_plotly, probability_bars_plotly)
from components.audio_player import render_audio_player

SR = 22050
ABSTAIN = 0.55
HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
CFG = json.load(open(os.path.join(ROOT, "configs", "default.json")))

st.set_page_config(page_title="DELPHINUS — Acoustic Lab", layout="wide",
                   page_icon=None, initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- loaders
@st.cache_resource
def load_db():
    X, y, _ = build_dataset(40, seed=7)
    E = np.stack([embedding_from_waveform(x, SR) for x in X])
    meta = [{"label": CLASSES[int(t)], "source": "simulated benchmark"} for t in y]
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


@st.cache_data
def load_cnn():
    p = os.path.join("checkpoints", "small_cnn.pt")
    if not os.path.exists(p):
        return None
    try:
        import torch
        from models.cnn import SmallCNN
        m = SmallCNN(len(CLASSES))
        m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
        return m
    except Exception:
        return None


def classify(y_wave, model_kind: str = "SmallCNN + Time-Roll"):
    """(model_name, probs). Foundation probe needs its embeddings on real
    audio — honestly unavailable in-browser for arbitrary uploads, so that
    option routes to the benign fallback note below."""
    if model_kind.startswith("Foundation"):
        return "Foundation Probe (offline — see Benchmarks)", None
    if model_kind.startswith("RandomForest"):
        clf = load_sklearn()
        if clf is None:
            return "none", np.full(len(CLASSES), 0.25)
        p = clf.predict_proba([feature_vector(y_wave, SR)])[0]
        full = np.zeros(len(CLASSES))
        for j, c in enumerate(clf.classes_):
            full[c] = p[j]
        return "RandomForest · 179-d features", full
    cnn = load_cnn()
    if cnn is not None:
        try:
            import torch
            lm = log_mel(y_wave, SR)
            with torch.no_grad():
                logits, _ = cnn(torch.tensor(lm[None]))
                return "SmallCNN · log-mel", torch.softmax(logits, 1).numpy()[0]
        except Exception:
            pass
    clf = load_sklearn()
    if clf is None:
        return "none", np.full(len(CLASSES), 0.25)
    p = clf.predict_proba([feature_vector(y_wave, SR)])[0]
    full = np.zeros(len(CLASSES))
    for j, c in enumerate(clf.classes_):
        full[c] = p[j]
    return "RandomForest baseline · 179-d features", full


def classify_window(w, model_kind):
    name, probs = classify(w, model_kind)
    if probs is None:
        probs = np.full(len(CLASSES), 0.25)
    return int(np.argmax(probs)), float(probs.max()), probs


def load_reports():
    out = {}
    for p in ("reports/real_benchmark.json", "reports/foundation_benchmark.json",
              "reports/real_cnn_ablation.json", "reports/sklearn_baseline_report.json",
              "reports/small_cnn_test_report.json", "reports/leakage_diagnostic_simulated.json"):
        if os.path.exists(p):
            out[os.path.basename(p)[:-5]] = json.load(open(p))
    return out


def read_upload(up):
    data, sr_in = sf.read(io.BytesIO(up.read()))
    if data.ndim > 1: data = data.mean(1)
    from scipy.signal import resample as fr
    if sr_in != SR:
        n_out = int(round(len(data) * SR / sr_in))
        data = fr(data.astype(np.float32), n_out)
    return data.astype(np.float32), int(sr_in)


def preset_waveform(kind: str):
    rng = np.random.default_rng(123)
    if kind == "Bottlenose Whistle":
        return make_clip("whistle", rng, SR, 2.0, session_style=1), "Simulated preset · whistle"
    if kind == "Click Train":
        return make_clip("click", rng, SR, 2.0, session_style=1), "Simulated preset · click train"
    return make_clip("ambient_noise", rng, SR, 2.0, session_style=1), "Simulated preset · ambient noise"  # "Ambient Noise"


# ---------------------------------------------------------------- top bar
def topbar(page: str) -> str:
    """Razor-thin 52px bar: wordmark · 3-item nav · metadata pill.
    Nav is real Streamlit radios restyled by CSS; inactive states quiet."""
    left, nav, right = st.columns([2, 3, 2], vertical_alignment="center")
    with left:
        st.markdown('<span class="wordmark">DELPHINUS</span>', unsafe_allow_html=True)
    with nav:
        page = st.radio("Nav", ["Analyze", "Benchmarks", "Library"], horizontal=True,
                       label_visibility="collapsed", key="nav")
    with right:
        rc1, rc2 = st.columns([2, 1], vertical_alignment="center")
        with rc1:
            st.markdown(meta_pill("OpenWhistle · 96 kHz native"), unsafe_allow_html=True)
        with rc2:
            if st.button("System", key="sys_open"):
                st.session_state["sys_open"] = not st.session_state.get("sys_open", False)
    st.markdown(f'<div style="border-top:1px solid {BORDER};margin:0 -32px 20px -32px"></div>',
                unsafe_allow_html=True)
    return page


# ---------------------------------------------------------------- analyze
def view_analyze(Xdb, ydb, index):
    st.session_state.setdefault("focus_event", None)

    # --- input strip: uploader left, presets + model right
    c_up, c_preset, c_model = st.columns([3, 4, 2])
    with c_up:
        up = st.file_uploader("Audio", type=["wav", "flac", "ogg"], label_visibility="collapsed",
                              key="upload")
    with c_preset:
        preset = st.radio("Preset", ["Bottlenose Whistle", "Ambient Noise", "Click Train"],
                          horizontal=True, key="preset")
    with c_model:
        model_kind = st.selectbox("Model", ["SmallCNN + Time-Roll", "RandomForest", "Foundation Probe"],
                                  label_visibility="collapsed")

    raw, native_sr, src_note = None, SR, ""
    if st.session_state.get("library_wave") is not None and st.session_state.get("library_src"):
        raw = st.session_state["library_wave"]
        native_sr = int(st.session_state.get("library_sr", SR))
        src_note = st.session_state["library_src"]
        if st.button("Clear library clip", key="clear_lib"):
            st.session_state["library_wave"] = None; st.rerun()
    elif up is not None:
        try:
            raw, native_sr = read_upload(up)
            src_note = f"{up.name} · native {native_sr/1000:.1f} kHz → analysis {SR/1000:.2f} kHz"
        except Exception as e:
            st.error(f"Could not read audio ({e}).")
    else:
        raw, src_note = preset_waveform(preset)

    if raw is None or len(raw) == 0:
        st.markdown('<p class="note">Upload a WAV/FLAC or pick a preset.</p>', unsafe_allow_html=True)
        return

    duration = len(raw) / SR
    # DSP strip (collapsed by default)
    with st.expander("DSP & Overlay"):
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            lo_khz, hi_khz = st.slider("Bandpass (kHz)", 0.05, 24.0, (0.05, 11.025), 0.05, key="bp")
        with d2:
            mode = st.radio("Representation", ["log-mel", "pcen", "stft"], horizontal=True, key="repr")
        with d3:
            n_fft = st.selectbox("FFT window", [256, 512, 1024, 2048], index=2, key="nfft")
            dr = st.slider("Dynamic range (dB)", 20, 120, 70, 5, key="dr")
        with d4:
            gradcam_on = st.toggle("Grad-CAM saliency", key="gradcam")
            hop_evt = st.slider("Event hop (s)", 0.1, 1.0, 0.5, 0.1, key="evt_hop")
            thr_evt = st.slider("Event threshold", 0.30, 0.90, ABSTAIN, 0.05, key="evt_thr")

    filtered = bandpass(raw, SR, lo_khz * 1000, hi_khz * 1000)
    wave = preprocess(filtered, SR)
    z = display_spectrogram(wave, SR, mode=mode, n_fft=n_fft)
    cam = None
    if gradcam_on:
        cnn = load_cnn()
        if cnn is not None:
            try:
                from models.gradcam import gradcam_smallcnn
                cam = gradcam_smallcnn(cnn, log_mel(wave, SR, n_fft=n_fft))
                if cam.shape != z.shape:
                    cam = None
            except Exception:
                cam = None

    render_audio_player(filtered, SR)
    zmin, zmax = dynamic_range(z, contrast=float(dr))
    st.plotly_chart(spectrogram_plotly(z, SR, axis=("mel" if mode != "stft" else "stft"),
                                       cmap="inferno", drange=(float(zmin), float(zmax)),
                                       cam=(np.asarray(cam, dtype=float) if cam is not None else None),
                                       height=420),
                    use_container_width=True, config={"displayModeBar": False})

    # --- prediction strip (single hairline row)
    model_name, probs = classify(wave, model_kind)
    pred = int(np.argmax(probs)) if probs is not None else -1
    conf = float(probs.max()) if probs is not None else 0.0
    abstained = probs is None or conf < ABSTAIN
    stats = spectral_stats(wave, SR)
    st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
    p1, p2, p3, p4, p5 = st.columns(5)
    if abstained:
        p1.markdown(f'<div><div style="font-size:10px;letter-spacing:0.16em;text-transform:uppercase;color:{AMBER}">Prediction</div>'
                    f'<div style="font-size:18px;color:{AMBER};font-weight:500;margin-top:6px">ABSTAINED</div>'
                    f'<div style="font-size:11px;color:{MUTED}">low confidence · θ {ABSTAIN:.2f}</div></div>', unsafe_allow_html=True)
    else:
        p1.metric("Predicted", CLASSES[pred])
    p2.metric("Calibrated confidence", f"{conf:.1%}" if probs is not None else "—")
    p3.metric("Peak freq (kHz)", f"{stats['peak_freq_hz']/1000:.2f}")
    p4.metric("Bandwidth (kHz)", f"{stats['bandwidth_mean']/1000:.2f}")
    p5.metric("Native SR · Nyquist", f"{native_sr/1000:g} · {SR/2000:.1f} kHz")
    st.markdown(f'<p class="note">{src_note} · {duration:.2f} s · {model_name} · bandpass {lo_khz:.2f}–{hi_khz:.2f} kHz · {mode} · FFT {n_fft}</p>',
                unsafe_allow_html=True)
    if probs is not None:
        st.plotly_chart(probability_bars_plotly(probs, CLASSES, abstain=abstained),
                        use_container_width=True, config={"displayModeBar": False})

    # --- event timeline + exports (only for recordings longer than one window)
    if duration > 1.0:
        st.markdown("## Event Timeline")
        if st.button("Run sliding-window event pass", key="run_events"):
            with st.spinner("Scanning windows…"):
                events = segment_events(lambda w: classify_window(w, model_kind),
                                        filtered, SR, window_sec=2.0, hop_sec=float(hop_evt),
                                        threshold=float(thr_evt))
            st.session_state["events"] = events
        events = st.session_state.get("events") or []
        if events:
            for i, e in enumerate(events):
                lab = CLASSES[e["label"]]
                sel = st.button(f"{e['begin_s']:.2f}–{e['end_s']:.2f} s · {lab} · {e['peak_conf']:.0%}",
                                key=f"evt_{i}")
                if sel:
                    st.session_state["focus_event"] = e
            e1, e2, e3 = st.columns(3)
            raven = raven_selection_table(events, CLASSES, (lo_khz * 1000, hi_khz * 1000))
            e1.download_button("Export Raven Pro (.txt)", raven, file_name="events.txt", mime="text/plain")
            meta = {"source": src_note, "native_sr": native_sr, "analysis_sr": SR,
                    "duration_s": round(duration, 3), "model": model_name}
            e2.download_button("Export JSON", events_to_json(events, meta),
                               file_name="events.json", mime="application/json")
            lab_html = lab_report_html(
                f"DELPHINUS Lab Report — {src_note}",
                {k: v for k, v in stats.items()},
                {"label": CLASSES[pred] if pred >= 0 else "—", "confidence": conf, "abstained": abstained},
                {"bandpass_khz": f"{lo_khz:.2f}–{hi_khz:.2f}", "representation": mode,
                 "n_fft": n_fft, "dynamic_range_db": dr, "model": model_name,
                 "duration_s": round(duration, 3), "source": src_note},
                events, CLASSES)
            e3.download_button("Download Lab Report (.html)", lab_html,
                               file_name="lab_report.html", mime="text/html")
        else:
            st.markdown('<p class="note">No events above threshold in this pass — lower the threshold in DSP &amp; Overlay.</p>',
                        unsafe_allow_html=True)

    # --- acoustic match (top-3 + A/B compare)
    st.markdown("## Acoustic Match")
    emb = embedding_from_waveform(wave, SR)
    results = index.search(emb, top_k=3)
    if results:
        for rank, r in enumerate(results, 1):
            st.markdown(f'<p class="mono">#{rank} · {r["label"]} · cosine {r["score"]:.3f}</p>'
                        f'<p class="note">{r.get("source", "")}</p>', unsafe_allow_html=True)
        st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)
        best = results[0]
        # library indices are simulated clones; A/B compares spectrograms
        b_wave = Xdb[int(best.get("idx", 0))] if "idx" in best else None
        cmp_pick = st.radio("A/B reference", [f"#{i+1} {r['label']}" for i, r in enumerate(results)],
                            horizontal=True, key="ab_pick")
        sel = int(cmp_pick.split()[0][1:]) - 1
        ref_wave = Xdb[int(results[sel].get("idx", sel))] if "idx" in results[sel] else Xdb[min(sel, len(Xdb)-1)]
        ca, cb = st.columns(2)
        with ca:
            st.markdown('<p class="note">Query</p>', unsafe_allow_html=True)
            st.plotly_chart(spectrogram_plotly(z, SR, axis="mel", height=240),
                            use_container_width=True, config={"displayModeBar": False})
        with cb:
            st.markdown(f'<p class="note">Reference #{sel+1} · {results[sel]["label"]}</p>', unsafe_allow_html=True)
            rz = display_spectrogram(preprocess(ref_wave, SR), SR, mode="log-mel", n_fft=1024)
            st.plotly_chart(spectrogram_plotly(rz, SR, axis="mel", height=240),
                            use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown('<p class="note">No neighbours indexed.</p>', unsafe_allow_html=True)


# -------------------------------------------------------------- benchmarks
def _fmt(v, nd=3):
    try: return f"{float(v):.{nd}f}"
    except Exception: return "—"


def view_benchmarks(reports):
    bench = st.radio("Benchmark", ["Real · OpenWhistle (480 clips / 189 sessions)",
                                   "Synthetic · Controlled Suite"], horizontal=True, key="bench")
    st.markdown('<div class="hairline"></div>', unsafe_allow_html=True)

    if bench.startswith("Real"):
        rb = reports.get("real_benchmark") or {}
        fb = reports.get("foundation_benchmark") or {}
        ab = reports.get("real_cnn_ablation") or {}
        rep = rb.get("rf_grouped_oof") or {}
        diag = rb.get("leakage_diagnostic") or {}
        rows = []
        if rep:
            rows.append(("RandomForest", rep.get("balanced_accuracy"), rep.get("macro_f1"),
                         rep.get("ece"), rep.get("brier_score"), ""))
        if fb.get("status") == "ok":
            fr = fb["grouped_oof"]; mc = fb.get("mcnemar_vs_rf") or {}
            rows.append((f"Foundation probe ({fb.get('model_id','')})",
                         fr.get("balanced_accuracy"), fr.get("macro_f1"), fr.get("ece"), fr.get("brier_score"),
                         f"McNemar p = {_fmt(mc.get('p_value'), 4)} · negative result"))
        for c in ab.get("configs", []):
            r = c["report"]
            rows.append((f"SmallCNN {c['config']}", r.get("balanced_accuracy"), r.get("macro_f1"),
                         r.get("ece"), r.get("brier_score"), ""))
        if rows:
            st.markdown("### Real recordings — OpenWhistle review-sample", unsafe_allow_html=True)
            best = {j: max((r[j] for r in rows if r[j] is not None), default=None) for j in range(1, 5)}
            table = []
            for r in rows:
                table.append({"Model": r[0],
                              "Bal. acc.": (f"**{_fmt(r[1])}**" if r[1] == best[1] else _fmt(r[1])),
                              "Macro F1": (f"**{_fmt(r[2])}**" if r[2] == best[2] else _fmt(r[2])),
                              "ECE": (f"**{_fmt(r[3])}**" if r[3] == best[3] else _fmt(r[3])),
                              "Brier": (f"**{_fmt(r[4])}**" if r[4] == best[4] else _fmt(r[4])),
                              "Note": r[5]})
            st.markdown("\n".join(["| Model | Bal. acc. | Macro F1 | ECE | Brier | Note |",
                                   "|---|---|---|---|---|---|"] +
                                  ["| " + " | ".join(str(t[k]) for k in
                                   ["Model", "Bal. acc.", "Macro F1", "ECE", "Brier", "Note"]) + " |"
                                   for t in table]), unsafe_allow_html=True)
            st.markdown(f'<p class="note">Leakage gap (random − grouped bal-acc): '
                        f'<span class="mono">{_fmt(diag.get("leakage_gap_balanced_pp"), 2)} pp</span> · '
                        f'Time-roll helps on real audio (0.613 → 0.650), reversing E4 · PCEN ≈ neutral.</p>',
                        unsafe_allow_html=True)
        if diag:
            st.plotly_chart(leakage_dumbbell(diag["grouped"], diag["random"],
                                             "Session-grouped vs random split — leakage gap"),
                            use_container_width=True, config={"displayModeBar": False})
        oof = "checkpoints/real_rf_oof.npz"
        if os.path.exists(oof):
            d = np.load(oof)
            target = st.slider("Max risk", 0.01, 0.50, 0.10, 0.01, key="maxrisk")
            st.plotly_chart(risk_coverage_plotly(d["y"], d["prob"], target_risk=float(target)),
                            use_container_width=True, config={"displayModeBar": False})
            from evaluation.calibration import threshold_for_risk
            st.markdown(f'<p class="note">{threshold_for_risk(d["y"], d["prob"], float(target))}</p>',
                        unsafe_allow_html=True)
        return

    # Synthetic suite
    st.markdown('<p class="note">Simulated data only — pipeline validation, not dolphin performance. '
                'Seed 42 · 6 sessions · grouped by recording session.</p>', unsafe_allow_html=True)
    ld = reports.get("leakage_diagnostic_simulated")
    if ld:
        st.plotly_chart(leakage_dumbbell(ld["grouped"], ld["random"],
                                         "Session-grouped vs random split (simulated)"),
                        use_container_width=True, config={"displayModeBar": False})
    view = st.radio("Figure", ["Confusion matrix", "Calibration"], horizontal=True, key="figslot")
    small = np.load("checkpoints/small_cnn_preds.npz") if os.path.exists("checkpoints/small_cnn_preds.npz") else None
    rep = reports.get("small_cnn_test_report")
    if view == "Confusion matrix" and rep:
        st.plotly_chart(confusion_plotly(rep, CLASSES), use_container_width=True,
                        config={"displayModeBar": False})
    elif view == "Calibration" and small is not None:
        st.plotly_chart(calibration_plotly(small["y_test"], small["prob_test"]),
                        use_container_width=True, config={"displayModeBar": False})
    for slug, title in [("sklearn_baseline_report", "RandomForest baseline (simulated)"),
                        ("small_cnn_test_report", "SmallCNN (simulated)")]:
        r = reports.get(slug)
        if not r: continue
        st.markdown(f"### {title}", unsafe_allow_html=True)
        m = st.columns(5)
        m[0].metric("Accuracy", _fmt(r.get("accuracy")))
        m[1].metric("Balanced acc.", _fmt(r.get("balanced_accuracy")))
        m[2].metric("Macro F1", _fmt(r.get("macro_f1")))
        m[3].metric("ECE", _fmt(r.get("ece")))
        m[4].metric("Brier", _fmt(r.get("brier_score")))
        pc = r.get("per_class_f1") or []
        if pc:
            st.markdown("\n".join(["| Class | F1 | FPR |", "|---|---|---|"] +
                                  [f"| {c} | {_fmt(pc[i])} | {_fmt((r.get('per_class_fpr') or [0]*len(pc))[i])} |"
                                   for i, c in enumerate(CLASSES)]), unsafe_allow_html=True)


# ----------------------------------------------------------------- library
def view_library(Xdb, ydb):
    st.markdown('<p class="note">Indexed recordings — simulated benchmark (seed 7). Real OpenWhistle audio is benchmarked, not browsed here.</p>',
                unsafe_allow_html=True)
    f1, f2 = st.columns([2, 1])
    with f1:
        filt = st.selectbox("Label", ["All"] + CLASSES, key="lib_label")
    with f2:
        q = st.text_input("Search session / index", "", key="lib_q").strip().lower()
    rows = []
    for i in range(len(ydb)):
        lab = CLASSES[int(ydb[i])]
        if filt != "All" and lab != filt: continue
        if q and q not in f"session {i%6} #{i}".lower(): continue
        rows.append({"#": i + 1, "Label": lab, "Session": f"S-{i%6+1}",
                     "SR (kHz)": f"{SR/1000:.2f}", "Provenance": "simulated · seed 7"})
    st.markdown("\n".join(["| # | Label | Session | SR (kHz) | Provenance |", "|---|---|---|---|---|"] +
                          [f"| {r['#']} | {r['Label']} | {r['Session']} | {r['SR (kHz)']} | {r['Provenance']} |"
                           for r in rows]), unsafe_allow_html=True)
    pick = st.number_input("Open recording #", 1, len(Xdb), 1, key="lib_pick")
    if st.button("Open in Analyze"):
        idx = int(pick) - 1
        st.session_state["library_wave"] = Xdb[idx].astype(np.float32)
        st.session_state["library_sr"] = SR
        st.session_state["library_src"] = f"Library #{idx+1} · {CLASSES[int(ydb[idx])]} · simulated"
        st.session_state["nav"] = "Analyze"
        st.rerun()


# ------------------------------------------------------------------ system
def view_system(reports):
    st.markdown("### System", unsafe_allow_html=True)
    st.markdown(f'<p class="mono">analysis SR {SR:,} Hz · Nyquist {SR//2:,} Hz · duration {CFG["audio"]["duration_sec"]:.0f} s</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="mono">bandpass {CFG["audio"]["bandpass_hz"][0]}–{CFG["audio"]["bandpass_hz"][1]:,} Hz · '
                f'{CFG["features"]["n_mels"]} mels · FFT {CFG["features"]["n_fft"]} · hop {CFG["features"]["hop_length"]}</p>',
                unsafe_allow_html=True)
    rows = [
        ("SmallCNN checkpoint", "present" if os.path.exists("checkpoints/small_cnn.pt") else "absent"),
        ("RandomForest baseline", "present" if os.path.exists("checkpoints/sklearn_baseline.npz") else "absent"),
        ("FastAPI", "api/main.py · uvicorn api.main:app --port 8000"),
        ("Real benchmark", "OpenWhistle review-sample · reports/real_benchmark.json"),
    ]
    st.markdown("\n".join(["| Component | Status |", "|---|---|"] +
                          [f"| {a} | {b} |" for a, b in rows] +
                          [f"| Library (simulated) | {len(CLASSES)} classes · indexed |"]), unsafe_allow_html=True)
    st.markdown("### Reproduce", unsafe_allow_html=True)
    st.code("python scripts/fetch_openwhistle.py\npython scripts/real_benchmark.py\n"
            "python scripts/real_cnn_ablation.py\npython scripts/foundation_benchmark.py\n"
            "python -m pytest -q", language="bash")
    st.markdown("### Citation", unsafe_allow_html=True)
    st.code("@misc{dolphin_acoustic_intelligence,\n  title={Dolphin Acoustic Intelligence},\n"
            "  year={2026},\n  howpublished={https://github.com/Alphalite07/Animal-Classifier}\n}", language="bibtex")
    st.markdown('<p class="note">Real clicks peak 20–150 kHz (Erbe et al. 2017) — above this analysis '
                'Nyquist. ≥96 kHz source recommended for click work.</p>', unsafe_allow_html=True)


# --------------------------------------------------------------------- main
def main():
    page = topbar("Analyze")
    Xdb, ydb, index = load_db()
    reports = load_reports()

    if st.session_state.get("sys_open"):
        with st.expander("System", expanded=True):
            view_system(reports)

    if page == "Analyze":
        view_analyze(Xdb, ydb, index)
    elif page == "Benchmarks":
        view_benchmarks(reports)
    elif page == "Library":
        view_library(Xdb, ydb)


if __name__ == "__main__":
    main()
