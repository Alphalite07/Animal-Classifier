"""Design system for the Dolphin Acoustic Intelligence workstation.

Single source of truth for colours, chart styling and Streamlit CSS.
Palette: near-black charcoal surfaces, off-white text, muted grey secondary
text, one restrained scientific blue accent. No gradients, no shadows,
small radii (6px), hairline borders. Inter for UI text, IBM Plex Mono /
ui-monospace for technical values.
"""
from __future__ import annotations
import numpy as np

BG = "#0E1116"
SURFACE = "#151A21"
SURFACE_2 = "#1A212B"
BORDER = "#262E3A"
TEXT = "#E6EAF0"
MUTED = "#8B96A5"
FAINT = "#5B6675"
ACCENT = "#4CC2D4"          # restrained scientific teal-blue
BLUE = "#5B8DEF"
AMBER = "#D9A441"
RED = "#E05D5D"
GREEN = "#4DBE8A"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; color: {TEXT}; }}
.stApp {{ background: {BG}; }}
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .stRadio label {{ font-size: 13px; }}
h1 {{ font-size: 20px !important; font-weight: 600; letter-spacing: -0.01em; color: {TEXT} !important; }}
h2 {{ font-size: 15px !important; font-weight: 600; color: {TEXT} !important; margin-top: 1.2rem !important; }}
h3 {{ font-size: 13px !important; font-weight: 600; color: {TEXT} !important; }}
p, li, .stCaption, [data-testid="stCaptionContainer"] p {{ color: {MUTED}; font-size: 13px; }}
.mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 12.5px; color: {TEXT}; }}
.muted {{ color: {MUTED}; font-size: 12.5px; }}
.sim-badge {{ display:inline-block; padding:1px 8px; border:1px solid {AMBER}; color:{AMBER};
  border-radius:4px; font-size:11px; font-weight:600; letter-spacing:0.04em; }}
.hairline {{ border-top:1px solid {BORDER}; margin:14px 0; }}
[data-testid="stMetric"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:6px; padding:10px 14px; }}
[data-testid="stMetricLabel"] p {{ color:{MUTED} !important; font-size:12px !important; }}
[data-testid="stMetricValue"] {{ color:{TEXT} !important; font-size:20px !important; font-weight:600; }}
.stButton>button {{ border-radius:6px; border:1px solid {BORDER}; background:{SURFACE_2}; color:{TEXT}; font-size:13px; }}
.stButton>button[kind="primary"] {{ background:{ACCENT}; border-color:{ACCENT}; color:#06202A; font-weight:600; }}
[data-testid="stAlert"] {{ border-radius:6px; font-size:13px; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:6px; }}
hr {{ border-color:{BORDER} !important; }}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stToolbar"] {{ visibility: hidden; }}
[data-testid="stDecoration"] {{ visibility: hidden; }}
.stSelectbox div[data-baseweb="select"] > div {{ background:{SURFACE_2}; border-color:{BORDER}; color:{TEXT}; }}
.stNumberInput input, .stTextInput input {{ background:{SURFACE_2} !important; color:{TEXT} !important; border-color:{BORDER} !important; }}
</style>
"""


def chart_style(fig, ax, title=None, xlabel=None, ylabel=None):
    """Consistent dark chart styling: no spines except bottom/left hairlines,
    muted ticks, off-white labels."""
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    if title: ax.set_title(title, fontsize=12, loc="left", pad=10, color=TEXT)
    if xlabel: ax.set_xlabel(xlabel, fontsize=11)
    if ylabel: ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(color=BORDER, linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    return fig


def waveform_fig(y, sr, title="Waveform"):
    import matplotlib.pyplot as plt
    t = np.arange(len(y)) / sr
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.plot(t, y, color=ACCENT, linewidth=0.6)
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(-1.05, 1.05)
    chart_style(fig, ax, title=title, xlabel="Time (s)", ylabel="Amplitude")
    fig.tight_layout()
    return fig


def spectrogram_fig(lm, sr=22050, n_fft=1024, hop=512, title="Log-mel spectrogram"):
    """Proper axes: mel-bin centre frequencies (Hz, log-ish display via bin
    edges) and time in seconds."""
    import matplotlib.pyplot as plt
    from feature_extraction.features import mel_filterbank
    freqs = np.linspace(0, sr / 2, lm.shape[0] + 1)
    times = np.arange(lm.shape[1]) * hop / sr
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(lm, aspect="auto", origin="lower", extent=[times[0], times[-1], 0, sr / 2],
                   cmap="viridis", vmin=-2.5, vmax=2.5)
    ax.set_yscale("symlog", linthresh=200)
    ax.set_yticks([100, 500, 1000, 2000, 4000, 8000])
    ax.get_yaxis().set_major_formatter(lambda v, p: f"{v:,.0f}")
    chart_style(fig, ax, title=title, xlabel="Time (s)", ylabel="Frequency (Hz)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
    cbar.set_label("log-mel (normalised)", color=MUTED, fontsize=10)
    cbar.ax.tick_params(colors=MUTED, labelsize=9)
    cbar.outline.set_color(BORDER)
    fig.tight_layout()
    return fig


def confusion_fig(rep, class_names, title="Confusion matrix (test split)"):
    import matplotlib.pyplot as plt
    cm = np.array(rep["confusion_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    chart_style(fig, ax, title=title)
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="left")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    vmax = cm.max() if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=11,
                    color="#FFFFFF" if cm[i, j] > 0.4 * vmax else "#334155")
    fig.tight_layout()
    return fig


def confidence_fig(y_true, probs, title="Confidence distribution"):
    import matplotlib.pyplot as plt
    correct = probs.argmax(1) == y_true
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bins = np.linspace(0, 1, 21)
    ax.hist(probs.max(1)[correct], bins=bins, color=GREEN, alpha=0.75, label="correct")
    ax.hist(probs.max(1)[~correct], bins=bins, color=RED, alpha=0.75, label="incorrect")
    ax.axvline(0.55, color=AMBER, linestyle="--", linewidth=1)
    ax.text(0.57, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] else 1, "abstention threshold 0.55",
            color=AMBER, fontsize=9)
    chart_style(fig, ax, title=title, xlabel="Max class probability", ylabel="Clips")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout()
    return fig


def leakage_gap_fig(grouped, random, title="Leakage gap: session-grouped vs random CV"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    x = np.arange(2)
    ax.bar(x - 0.18, [grouped["accuracy_mean"], grouped["balanced_accuracy_mean"]], width=0.36, color=ACCENT, label="session-grouped")
    ax.bar(x + 0.18, [random["accuracy_mean"], random["balanced_accuracy_mean"]], width=0.36, color=AMBER, label="random split")
    ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Balanced accuracy"])
    ax.set_ylim(0, 1.05)
    for xi, v in zip(list(x - 0.18) + list(x + 0.18),
                     [grouped["accuracy_mean"], grouped["balanced_accuracy_mean"], random["accuracy_mean"], random["balanced_accuracy_mean"]]):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=10, color=TEXT)
    chart_style(fig, ax, title=title, ylabel="Score")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout()
    return fig


def risk_coverage_fig(y_true, probs, target_risk=0.10, title="Risk–coverage curve"):
    import matplotlib.pyplot as plt
    from evaluation.calibration import risk_coverage, threshold_for_risk
    rc = risk_coverage(y_true, probs)
    thr = threshold_for_risk(y_true, probs, target_risk)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(rc["coverage"], rc["risk"], color=ACCENT, linewidth=1.5)
    ax.axhline(target_risk, color=AMBER, linestyle="--", linewidth=1)
    ax.text(0.02, target_risk + 0.015, f"target risk {target_risk:.0%}", color=AMBER, fontsize=9)
    if thr["threshold"] is not None:
        ax.axvline(thr["coverage"], color=GREEN, linestyle=":", linewidth=1)
        ax.text(thr["coverage"] + 0.02, 0.02, f'threshold {thr["threshold"]:.2f}\ncoverage {thr["coverage"]:.0%}',
                color=GREEN, fontsize=9)
    chart_style(fig, ax, title=title, xlabel="Coverage (fraction answered)", ylabel="Selective risk (error rate)")
    ax.set_xlim(0, 1); ax.set_ylim(0, max(0.05, float(rc["risk"].max()) * 1.1))
    fig.tight_layout()
    return fig


def gradcam_overlay_fig(logmel, cam, title="Grad-CAM saliency over log-mel"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.imshow(logmel, aspect="auto", origin="lower", cmap="viridis", vmin=-2.5, vmax=2.5)
    ax.imshow(cam, aspect="auto", origin="lower", cmap="jet", alpha=0.55, vmin=0, vmax=1)
    chart_style(fig, ax, title=title, xlabel="Frame", ylabel="Mel bin")
    fig.tight_layout()
    return fig


def calibration_fig(y_true, probs, title="Calibration (reliability)"):
    import matplotlib.pyplot as plt
    conf = probs.max(1); correct = (probs.argmax(1) == y_true)
    xs, ys = [], []
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        m = (conf >= lo) & (conf <= hi if i == 9 else conf < hi)
        if m.sum() >= 2:
            xs.append(conf[m].mean()); ys.append(correct[m].mean())
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], color=FAINT, linestyle="--", linewidth=1, label="perfect")
    if xs: ax.plot(xs, ys, "o-", color=ACCENT, linewidth=1.5, label="model")
    chart_style(fig, ax, title=title, xlabel="Mean confidence", ylabel="Accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout()
    return fig
