"""Design system — Swiss-instrument acoustic workbench.

Rules (enforced here, applied everywhere):
- True monochrome palette on carbon #09090B. ONE ink scale, hairlines only.
- No metric cards, no boxed grids: hierarchy comes from whitespace, hairline
  rules and typographic pairs (10px tracked label over 26px tabular number).
- Amber #F59E0B is reserved for warnings / abstention / peak markers only.
- Inter for UI, IBM Plex Mono (tabular-nums) for every number.
- Max-width 1180px container; top bar is a single 52px row (see app.py).

This module also owns the Plotly figure helpers (leakage dumbbell,
risk–coverage, confusion/calibration, spectrograms). The legacy matplotlib
helpers are kept as thin compatibility shims so nothing else in the repo
that imports them breaks.
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------- palette
BG        = "#09090B"   # canvas — true deep carbon
SURFACE   = "#111114"   # elevated surface (dropzone / popover only)
SURFACE_2 = "#16161A"   # widget fill
BORDER    = "#1E1E22"   # hairline
TEXT      = "#F4F4F5"   # primary ink
SECONDARY = "#71717A"   # secondary ink
MUTED     = "#52525B"   # muted ink
ACCENT    = "#E5E7EB"   # one restrained signal colour: crisp white
AMBER     = "#F59E0B"   # warnings / abstention / peak markers ONLY

# legacy aliases (older imports referenced these names)
FAINT = MUTED
BLUE = ACCENT
RED = AMBER
GREEN = ACCENT

PLOT_TEMPLATE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG,
    font=dict(family="Inter, -apple-system, sans-serif", color=SECONDARY, size=11),
    xaxis=dict(gridcolor=BORDER, zeroline=False, linecolor=BORDER, tickfont=dict(size=10)),
    yaxis=dict(gridcolor=BORDER, zeroline=False, linecolor=BORDER, tickfont=dict(size=10)),
    margin=dict(l=8, r=8, t=8, b=8),
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] {{ font-family:'Inter', -apple-system, sans-serif; color:{TEXT}; font-variant-numeric:tabular-nums; }}
.stApp {{ background:{BG}; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none !important; }}
[data-testid="stHeader"] {{ background:transparent !important; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ visibility:hidden; }}
.block-container {{ max-width:1180px !important; padding:0 32px 64px 32px !important; }}
h1 {{ font-size:15px !important; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; color:{TEXT} !important; margin:0 !important; }}
h2 {{ font-size:11px !important; font-weight:500; letter-spacing:0.14em; text-transform:uppercase; color:{SECONDARY} !important; margin:28px 0 8px 0 !important; }}
h3 {{ font-size:11px !important; font-weight:500; letter-spacing:0.14em; text-transform:uppercase; color:{SECONDARY} !important; margin:22px 0 8px 0 !important; }}
p, li {{ color:{SECONDARY}; font-size:13px; line-height:1.55; }}
.stCaption, [data-testid="stCaptionContainer"] p {{ color:{MUTED} !important; font-size:11px !important; }}
.mono {{ font-family:'IBM Plex Mono', ui-monospace, monospace; font-size:12px; color:{TEXT}; font-variant-numeric:tabular-nums; }}
.muted {{ color:{MUTED}; font-size:11px; }}
.note {{ color:{MUTED}; font-size:11px; letter-spacing:0.02em; }}
.hairline {{ border-top:1px solid {BORDER}; margin:18px 0; }}
.wordmark {{ font-family:'IBM Plex Mono', ui-monospace, monospace; font-size:13px; letter-spacing:0.32em; color:{TEXT}; white-space:nowrap; }}
.pill {{ display:inline-block; padding:2px 10px; border:1px solid {BORDER}; border-radius:999px;
  font-size:11px; color:{SECONDARY}; background:transparent; white-space:nowrap; }}
.amber-badge {{ display:inline-block; padding:2px 10px; border:1px solid {AMBER}; color:{AMBER};
  border-radius:999px; font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:0.12em; }}
/* bare metric readouts: label over 26px light tabular number, NO box */
[data-testid="stMetric"] {{ background:transparent !important; border:none !important; padding:0 !important; }}
[data-testid="stMetricLabel"] p {{ color:{SECONDARY} !important; font-size:10px !important; letter-spacing:0.16em; text-transform:uppercase; }}
[data-testid="stMetricValue"] {{ color:{TEXT} !important; font-size:26px !important; font-weight:300 !important; font-variant-numeric:tabular-nums; }}
[data-testid="stMetricDelta"] {{ display:none; }}
.stButton>button {{ border-radius:999px; border:1px solid {BORDER}; background:transparent; color:{TEXT}; font-size:12px; padding:2px 14px; }}
.stButton>button:hover {{ border-color:{SECONDARY}; color:{TEXT}; }}
.stButton>button[kind="primary"] {{ background:{TEXT}; border-color:{TEXT}; color:{BG}; font-weight:500; }}
.stButton>button[kind="primary"]:hover {{ background:{ACCENT}; }}
.stDownloadButton>button {{ border-radius:999px; border:1px solid {BORDER}; background:transparent; color:{SECONDARY}; font-size:12px; padding:2px 14px; }}
.stDownloadButton>button:hover {{ border-color:{SECONDARY}; color:{TEXT}; }}
[data-testid="stAlert"] {{ background:transparent !important; border:1px solid {BORDER}; border-radius:0; font-size:12px; }}
[data-testid="stDataFrame"] {{ border-top:1px solid {BORDER}; border-bottom:1px solid {BORDER}; }}
[data-testid="stExpander"] {{ border:none !important; border-top:1px solid {BORDER} !important; border-radius:0 !important; background:transparent !important; }}
[data-testid="stExpander"] summary p {{ font-size:11px !important; letter-spacing:0.14em; text-transform:uppercase; color:{SECONDARY} !important; }}
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div,
.stTextInput input, .stNumberInput input {{ background:{SURFACE} !important; border-color:{BORDER} !important; color:{TEXT} !important; border-radius:6px; }}
[data-testid="stRadio"] {{ margin:0; }}
[data-testid="stRadio"] label p, .stSlider label p {{ font-size:11px !important; letter-spacing:0.1em; text-transform:uppercase; color:{SECONDARY} !important; }}
[data-testid="stFileUploader"] section {{ border:1px solid {BORDER}; border-radius:8px; background:{SURFACE}; }}
[data-testid="stFileUploader"] button {{ border-radius:999px; border:1px solid {BORDER}; background:transparent; color:{TEXT}; font-size:12px; }}
hr {{ border-color:{BORDER} !important; }}
::-webkit-scrollbar {{ width:10px; height:10px; }}
::-webkit-scrollbar-thumb {{ background:{BORDER}; border-radius:5px; }}
::-webkit-scrollbar-track {{ background:{BG}; }}
</style>
"""


def meta_pill(text: str) -> str:
    return f'<span class="pill">{text}</span>'


def metric_pair(label: str, value: str) -> str:
    """Bare typographic metric: 10px tracked label, 26px light number."""
    return (f'<div><div style="font-size:10px;letter-spacing:0.16em;text-transform:uppercase;'
            f'color:{SECONDARY}">{label}</div>'
            f'<div style="font-size:26px;font-weight:300;color:{TEXT};'
            f'font-variant-numeric:tabular-nums">{value}</div></div>')


# ---------------------------------------------------------------- Plotly
def _fig(**kw):
    import plotly.graph_objects as go
    fig = go.Figure(**kw)
    fig.update_layout(**PLOT_TEMPLATE)
    return fig


def _freq_axis_khz(y: np.ndarray, sr: int, axis: str) -> np.ndarray:
    """Display-frequency axis in kHz for a spectrogram matrix.

    axis: 'mel' (band centres via mel_filterbank edges), 'stft' (linear bins).
    """
    from feature_extraction.features import mel_filterbank
    if axis == "mel":
        n_fft = 1024
        fb = mel_filterbank(sr, n_fft, y.shape[0])
        centres = np.arange(fb.shape[1]) / n_fft * sr
        weights = fb / (fb.sum(1, keepdims=True) + 1e-12)
        return (weights @ centres) / 1000.0
    return np.linspace(0, sr / 2, y.shape[0]) / 1000.0


def spectrogram_plotly(z, sr: int, axis: str = "mel", hop: int = 512,
                       title: str = "", cmap: str = "inferno",
                       drange: tuple[float, float] | None = None,
                       cam=None, height: int = 420):
    """Interactive heatmap. z: (freq×time) dB-ish matrix. Hover reads
    (Time s, Freq kHz, Power). cam: optional Grad-CAM saliency (same shape)."""
    freqs = _freq_axis_khz(z, sr, axis)
    times = np.arange(z.shape[1]) * hop / sr
    if drange is not None:
        # Anchor the display window to the DATA, not the requested range:
        # log-mel is z-scored (~[-3,3]) while STFT-dB spans ~[-160,0], so a
        # fixed "70 dB below peak" window washes log-mel to one colour.
        # Use [p1, p99.9] of the actual matrix, trimmed by the slider's
        # fraction of the total span so the slider still does something.
        dlo = float(np.nanpercentile(z, 1)); dhi = float(np.nanpercentile(z, 99.9))
        if dhi <= dlo: dhi = dlo + 1.0
        contrast = max(1.0, drange[1] - drange[0])
        span = dhi - dlo
        win = min(span, max(0.15 * span, span * contrast / 160.0 * 8))
        win = min(win, span)
        lo, hi = dhi - win, dhi
    else:
        lo, hi = float(np.nanpercentile(z, 5)), float(np.nanpercentile(z, 99))
        if hi <= lo: hi = lo + 1.0
    fig = _fig()
    fig.add_heatmap(x=times, y=freqs, z=np.flipud(z),
                    zmin=lo, zmax=hi, colorscale=cmap, zsmooth=False,
                    hovertemplate="Time %{x:.3f} s<br>Freq %{y:.2f} kHz<br>Power %{z:.1f} dB<extra></extra>",
                    colorbar=dict(x=0.995, thickness=8, tickfont=dict(size=9, color=SECONDARY),
                                  outlinewidth=0))
    if cam is not None:
        fig.add_heatmap(x=times, y=freqs, z=np.flipud(cam), zmin=0, zmax=1,
                        colorscale=[[0, "rgba(245,158,11,0)"], [0.6, "rgba(245,158,11,0.35)"],
                                    [1, "rgba(245,158,11,0.85)"]],
                        showscale=False, opacity=0.85,
                        hovertemplate="Grad-CAM %{z:.2f}<extra></extra>")
    fig.update_layout(height=height, margin=dict(l=4, r=4, t=4, b=4), title=dict(text=title, font=dict(size=11, color=SECONDARY)))
    fig.update_xaxes(title=dict(text="Time (s)", font=dict(size=10, color=MUTED)), showgrid=False)
    fig.update_yaxes(title=dict(text="Frequency (kHz)", font=dict(size=10, color=MUTED)),
                     type="linear", range=[freqs[0], freqs[-1]])
    fig.update_layout(dragmode="zoom")
    return fig


def leakage_dumbbell(grouped: dict, random: dict, title: str = ""):
    """Slope/dumbbell: grouped vs random for accuracy + balanced accuracy."""
    fig = _fig()
    labels = ["Accuracy", "Balanced accuracy"]
    g = [grouped["accuracy_mean"], grouped["balanced_accuracy_mean"]]
    r = [random["accuracy_mean"], random["balanced_accuracy_mean"]]
    y = [1, 0]
    for i, lab in enumerate(labels):
        fig.add_scatter(x=[g[i], r[i]], y=[y[i], y[i]], mode="lines",
                        line=dict(color=MUTED, width=1), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=g, y=y, mode="markers+text", text=[f"{v:.3f}" for v in g],
                    textposition="middle left", textfont=dict(size=10, color=SECONDARY),
                    marker=dict(size=10, color=ACCENT), name="Session-grouped", hovertemplate="Grouped %{x:.3f}<extra></extra>")
    fig.add_scatter(x=r, y=y, mode="markers+text", text=[f"{v:.3f}" for v in r],
                    textposition="middle right", textfont=dict(size=10, color=SECONDARY),
                    marker=dict(size=10, color=AMBER, symbol="diamond"), name="Random split",
                    hovertemplate="Random %{x:.3f}<extra></extra>")
    fig.update_layout(height=230, margin=dict(l=8, r=40, t=44, b=8),
                      title=dict(text=title, font=dict(size=11, color=SECONDARY), x=0))
    fig.update_xaxes(range=[0.45, 1.03], title=dict(text="Score", font=dict(size=10, color=MUTED)))
    fig.update_yaxes(tickvals=y, ticktext=labels, showgrid=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.32, font=dict(size=10, color=SECONDARY),
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


def risk_coverage_plotly(y_true, probs, target_risk: float = 0.10):
    from evaluation.calibration import risk_coverage, threshold_for_risk
    rc = risk_coverage(y_true, probs)
    thr = threshold_for_risk(y_true, probs, target_risk)
    fig = _fig()
    fig.add_scatter(x=rc["coverage"], y=rc["risk"], mode="lines",
                    line=dict(color=ACCENT, width=1.5),
                    hovertemplate="Coverage %{x:.2f}<br>Risk %{y:.3f}<extra></extra>", showlegend=False)
    fig.add_hline(y=target_risk, line=dict(color=AMBER, width=1, dash="dash"))
    if thr["threshold"] is not None:
        fig.add_vline(x=thr["coverage"], line=dict(color=ACCENT, width=1, dash="dot"))
        fig.add_annotation(x=thr["coverage"], y=target_risk, text=f"θ {thr['threshold']:.2f} · cov {thr['coverage']:.0%}",
                           showarrow=False, xshift=8, yshift=10, font=dict(size=10, color=TEXT))
    fig.update_layout(height=320, title=dict(text="Risk–coverage (AURC)", font=dict(size=11, color=SECONDARY)))
    fig.update_xaxes(title=dict(text="Coverage — fraction answered", font=dict(size=10, color=MUTED)), range=[0, 1])
    fig.update_yaxes(title=dict(text="Selective risk", font=dict(size=10, color=MUTED)))
    return fig


def confusion_plotly(rep, class_names):
    cm = np.array(rep["confusion_matrix"], dtype=float)
    norm = cm / (cm.sum(1, keepdims=True) + 1e-12)
    fig = _fig()
    fig.add_heatmap(z=np.flipud(norm), x=class_names, y=list(reversed(class_names)),
                    text=np.flipud(cm), texttemplate="%{text:.0f}",
                    textfont=dict(size=12, color=TEXT),
                    colorscale=[[0, BG], [1, "#3F3F46"]], zmin=0, zmax=1,
                    hovertemplate="True %{y}<br>Pred %{x}<br>%{z:.1%}<extra></extra>", showscale=False)
    fig.update_layout(height=340)
    fig.update_xaxes(title=dict(text="Predicted", font=dict(size=10, color=MUTED)))
    fig.update_yaxes(title=dict(text="True", font=dict(size=10, color=MUTED)))
    return fig


def calibration_plotly(y_true, probs):
    conf = probs.max(1); correct = (probs.argmax(1) == y_true).astype(float)
    xs, ys, ns = [], [], []
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        m = (conf >= lo) & (conf <= hi if i == 9 else conf < hi)
        if m.sum() >= 2:
            xs.append(float(conf[m].mean())); ys.append(float(correct[m].mean())); ns.append(int(m.sum()))
    fig = _fig()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, width=1, dash="dash"),
                    name="Perfect", hoverinfo="skip")
    if xs:
        fig.add_scatter(x=xs, y=ys, mode="lines+markers",
                        line=dict(color=ACCENT, width=1.5), marker=dict(size=7, color=ACCENT),
                        name="Model", hovertemplate="Conf %{x:.2f}<br>Acc %{y:.2f}<extra></extra>")
    fig.update_layout(height=340, title=dict(text="Calibration (reliability)", font=dict(size=11, color=SECONDARY)),
                      legend=dict(font=dict(size=10, color=SECONDARY), bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(title=dict(text="Mean confidence", font=dict(size=10, color=MUTED)), range=[0, 1])
    fig.update_yaxes(title=dict(text="Accuracy", font=dict(size=10, color=MUTED)), range=[0, 1])
    return fig


def probability_bars_plotly(probs, class_names, abstain: bool = False):
    """Thin 3px monochrome class-probability bars for the prediction strip."""
    fig = _fig()
    order = np.argsort(probs)[::-1]
    fig.add_bar(y=[class_names[i] for i in order], x=[float(probs[i]) for i in order],
                orientation="h", marker=dict(color=ACCENT),
                hovertemplate="%{y}: %{x:.1%}<extra></extra>", showlegend=False)
    fig.update_layout(height=24 * len(class_names) + 30, margin=dict(l=4, r=4, t=4, b=4),
                      bargap=0.55)
    fig.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color=SECONDARY))
    return fig


# ------------------------------------------------- legacy matplotlib shims
def chart_style(fig, ax, title=None, xlabel=None, ylabel=None):
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(BORDER)
    ax.tick_params(colors=SECONDARY, labelsize=10)
    ax.xaxis.label.set_color(SECONDARY); ax.yaxis.label.set_color(SECONDARY)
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
    import matplotlib.pyplot as plt
    times = np.arange(lm.shape[1]) * hop / sr
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(lm, aspect="auto", origin="lower", extent=[times[0], times[-1], 0, sr / 2],
                   cmap="inferno", vmin=-2.5, vmax=2.5)
    ax.set_yscale("symlog", linthresh=200)
    ax.set_yticks([100, 500, 1000, 2000, 4000, 8000])
    ax.get_yaxis().set_major_formatter(lambda v, p: f"{v:,.0f}")
    chart_style(fig, ax, title=title, xlabel="Time (s)", ylabel="Frequency (Hz)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
    cbar.set_label("log-mel (normalised)", color=SECONDARY, fontsize=10)
    cbar.ax.tick_params(colors=MUTED, labelsize=9)
    cbar.outline.set_color(BORDER)
    fig.tight_layout()
    return fig


def confusion_fig(rep, class_names, title="Confusion matrix (test split)"):
    import matplotlib.pyplot as plt
    cm = np.array(rep["confusion_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=max(1, cm.max()))
    chart_style(fig, ax, title=title)
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="left"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    vmax = cm.max() if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=11,
                    color="#09090B" if cm[i, j] > 0.4 * vmax else TEXT)
    fig.tight_layout()
    return fig


def confidence_fig(y_true, probs, title="Confidence distribution"):
    import matplotlib.pyplot as plt
    correct = probs.argmax(1) == y_true
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bins = np.linspace(0, 1, 21)
    ax.hist(probs.max(1)[correct], bins=bins, color=ACCENT, alpha=0.75, label="correct")
    ax.hist(probs.max(1)[~correct], bins=bins, color=AMBER, alpha=0.75, label="incorrect")
    ax.axvline(0.55, color=AMBER, linestyle="--", linewidth=1)
    ax.text(0.57, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] else 1, "abstention threshold 0.55",
            color=AMBER, fontsize=9)
    chart_style(fig, ax, title=title, xlabel="Max class probability", ylabel="Clips")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout()
    return fig


def leakage_gap_fig(grouped, random, title="Leakage gap"):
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
        ax.axvline(thr["coverage"], color=ACCENT, linestyle=":", linewidth=1)
        ax.text(thr["coverage"] + 0.02, 0.02, f'threshold {thr["threshold"]:.2f}\ncoverage {thr["coverage"]:.0%}',
                color=TEXT, fontsize=9)
    chart_style(fig, ax, title=title, xlabel="Coverage (fraction answered)", ylabel="Selective risk (error rate)")
    ax.set_xlim(0, 1); ax.set_ylim(0, max(0.05, float(rc["risk"].max()) * 1.1))
    fig.tight_layout()
    return fig


def gradcam_overlay_fig(logmel, cam, title="Grad-CAM saliency over log-mel"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.imshow(logmel, aspect="auto", origin="lower", cmap="inferno", vmin=-2.5, vmax=2.5)
    ax.imshow(cam, aspect="auto", origin="lower", cmap="YlOrBr", alpha=0.55, vmin=0, vmax=1)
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
