#!/usr/bin/env python3
"""Publication-style mechanism figures for paper7 (ICML + MLSys).

Follows Sivia publication aesthetics / fundamental visual grammar:
  - white background, thin strokes, restrained semantic palette
  - role grammar: operator = small bounded shape, state = strip/band,
    focal mechanism = simple glyph, evidence = atomic chart
  - two connector weights, grayscale-safe, no PPT cards/shadows/gradients
  - sentence-case labels, small type sized for a ~3.4in column
  - no decorative whitespace; meaningful-content hull fills the canvas
Outputs vector PDFs into both paper7 fig dirs.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import matplotlib.patches as mpatches

ROOT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
        "papers/paper7")
OUTS = [os.path.join(ROOT, v, "figs") for v in ("latex_icml", "latex_mlsys")]
for d in OUTS:
    os.makedirs(d, exist_ok=True)

# restrained semantic palette (grayscale-safe via line weight too)
INK = "#1a1a1a"
DC = "#1f4e79"       # DC / bias — deep blue
FP8 = "#b22222"      # FP8 cliff — deep red
INT8 = "#2e6b3e"     # INT8/zero-point immune — green
GREY = "#6b6b6b"
LIGHT = "#e8e8e8"
FONT = "DejaVu Sans"


def box(ax, x, y, w, h, text, edge=INK, face="white", fs=7, lw=0.9,
        rounded=False, bold=False, ha="center"):
    if rounded:
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.06",
                           linewidth=lw, edgecolor=edge, facecolor=face,
                           zorder=2)
    else:
        p = Rectangle((x, y), w, h, linewidth=lw, edgecolor=edge,
                      facecolor=face, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha=ha, va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", zorder=3,
            family=FONT, linespacing=1.2)
    return p


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.0, style="-|>", ls="-",
          rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                        mutation_scale=9, linewidth=lw, color=color,
                        linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                        zorder=1, shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    return a


def base(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


# ============================================================
# ICML mechanism figure: the lattice trap
# Reading spine (left->right): DC-dominated key -> e4m3 step law
# -> tie straddling -> content-coupled residual -> softmax failure
# Lower lane: two interventions (zero-point / scale shift) that
# remove the trap.  Focal zone = the binade glyph at center.
# ============================================================
def icml_lattice():
    fig, ax = base((7.0, 3.5))
    ax.text(0.5, 0.97, "The lattice trap: how a DC offset turns FP8 into content-coupled error",
            ha="center", va="top", fontsize=9.5, fontweight="bold", family=FONT)

    # --- top spine: four operators ---
    y = 0.62
    box(ax, 0.02, y - 0.09, 0.20, 0.18,
        "Layer-0 key\nk = b + x\n||b|| / ||x|| \u2248 20",
        edge=DC, fs=7)
    box(ax, 0.27, y - 0.09, 0.20, 0.18,
        "e4m3 step grows\n\u03b7(v) \u221d |v|\nmantissa spent on b",
        edge=FP8, fs=7)
    box(ax, 0.52, y - 0.09, 0.20, 0.18,
        "b near binade tie\n\u03c6 = |b|/\u03b7 \u2248 0.5\nAC straddles tie",
        edge=FP8, fs=7)
    box(ax, 0.77, y - 0.09, 0.21, 0.18,
        "Residual r = Q(k)\u2212k\ntoken-varying,\nper-token aligned",
        edge=INK, fs=6.2)
    arrow(ax, 0.225, y, 0.265, y, lw=1.2)
    arrow(ax, 0.475, y, 0.515, y, lw=1.2)
    arrow(ax, 0.725, y, 0.765, y, lw=1.2)

    # --- focal binade glyph (center) ---
    gx, gy, gw, gh = 0.52, 0.30, 0.20, 0.20
    ax.add_patch(Rectangle((gx, gy), gw, gh, fill=False, edgecolor=GREY,
                           lw=0.8, ls="--"))
    # grid lines of a binade cell with a tie at the middle
    for i in range(5):
        xx = gx + 0.02 + i * (gw - 0.04) / 4
        ax.plot([xx, xx], [gy + 0.03, gy + gh - 0.03], color=LIGHT, lw=0.8)
    tie = gx + gw / 2
    ax.plot([tie, tie], [gy + 0.02, gy + gh - 0.02], color=FP8, lw=1.2, ls=":")
    # b (DC) marker near the tie
    ax.plot([tie - 0.012], [gy + gh / 2], "o", color=DC, ms=6, zorder=4)
    ax.text(tie - 0.012, gy + gh + 0.02, "b", color=DC, ha="center",
            fontsize=8, fontweight="bold")
    # x (AC) span crossing the tie
    ax.annotate("", xy=(tie + 0.055, gy + 0.05), xytext=(tie - 0.045, gy + 0.05),
                arrowprops=dict(arrowstyle="<->", color=FP8, lw=1.2))
    ax.text(gx + gw / 2, gy - 0.015, "AC x crosses tie \u2192 r flips",
            ha="center", fontsize=6.2, color=FP8)
    ax.text(gx - 0.006, gy + gh - 0.01, "tie", ha="right", va="top",
            fontsize=6.2, color=FP8)

    # --- lower lane: two interventions ---
    box(ax, 0.02, 0.06, 0.30, 0.16,
        "Per-channel zero-point\nsubtracts channel min\n\u2192 DC absorbed",
        edge=INT8, fs=6.8)
    box(ax, 0.37, 0.06, 0.26, 0.16,
        "Shift DC 1% off tie\n(\u03b1 = 0.99 probe)\n\u2192 benign placement",
        edge=GREY, fs=6.8)
    box(ax, 0.68, 0.06, 0.30, 0.16,
        "Result: INT8 and\nasymmetric FP8 are\nBF16-identical",
        edge=INT8, fs=6.8)
    arrow(ax, 0.17, 0.22, 0.17, 0.27, color=INT8, lw=1.0, ls="--")
    arrow(ax, 0.50, 0.22, 0.50, 0.27, color=GREY, lw=1.0, ls="--")
    arrow(ax, 0.83, 0.14, 0.83, 0.27, color=INT8, lw=1.0, ls="--")

    # caption band
    ax.text(0.5, 0.015,
            "Claim: the cliff needs a per-channel zero-point to be absent; it is a lattice-placement failure, not an 8-bit failure.",
            ha="center", va="bottom", fontsize=6.8, color=GREY, style="italic")
    return fig


# ============================================================
# MLSys mechanism figure: deployment failure + repair decision
# Reading spine: enable flag -> speed gain -> silent app cliff
# -> layer-0 localization -> skip-0 repair.  Evidence strip at
# bottom shows the three measured quantities (speed / quality /
# repair) as a compact comparison, not a UI card.
# ============================================================
def mlsys_deploy():
    fig, ax = base((7.0, 3.5))
    ax.text(0.5, 0.97, "One flag, two outcomes: FP8 KV-cache speed gain and the silent layer-0 application cliff",
            ha="center", va="top", fontsize=9.0, fontweight="bold", family=FONT)

    y = 0.70
    box(ax, 0.02, y - 0.08, 0.18, 0.16, "kv_cache_dtype\n= fp8_e4m3", fs=7)
    box(ax, 0.25, y - 0.08, 0.20, 0.16, "Decode faster\nKV pool doubled", edge=INT8, fs=7)
    box(ax, 0.50, y - 0.08, 0.22, 0.16, "Silent app failure\nLongBench \u221288%\nRAG 87\u21927% hit", edge=FP8, fs=7)
    box(ax, 0.77, y - 0.08, 0.21, 0.16, "Traces to layer 0\nkey cache only", edge=DC, fs=7)
    arrow(ax, 0.205, y, 0.245, y, lw=1.2)
    arrow(ax, 0.455, y, 0.495, y, lw=1.2)
    arrow(ax, 0.725, y, 0.765, y, lw=1.2)

    # diagnosis spine
    box(ax, 0.10, 0.40, 0.34, 0.14,
        "Prove necessity:\nzero k_proj bias \u2192 gap +2.41 \u2192 +0.08\ninject bias into Llama \u2192 no cliff",
        edge=GREY, fs=6.6)
    box(ax, 0.56, 0.40, 0.34, 0.14,
        "One-line repair:\nskip layer-0 KV quantization\nBF16 quality at 96\u2013100% FP8 speed",
        edge=INT8, fs=6.6)
    arrow(ax, 0.27, 0.54, 0.27, 0.60, color=GREY, lw=1.0, ls="--")
    arrow(ax, 0.73, 0.54, 0.73, 0.60, color=INT8, lw=1.0, ls="--")

    # evidence strip (compact comparison, not cards)
    ax.plot([0.05, 0.95], [0.34, 0.34], color=LIGHT, lw=0.8)
    cols = [(0.20, "speed", "+69%", INT8),
            (0.50, "quality", "\u221288%", FP8),
            (0.80, "repair", "96\u2013100%", INT8)]
    for x, name, val, col in cols:
        ax.text(x, 0.28, name, ha="center", fontsize=6.8, color=GREY)
        ax.text(x, 0.18, val, ha="center", fontsize=12, fontweight="bold", color=col)
    # note on PPL vs app
    ax.text(0.5, 0.08,
            "Scale repair (\u03b1 = 1.02 in serving) restores PPL but not application F1 \u2014 skip-0 stays the application-safe default.",
            ha="center", fontsize=6.6, color=GREY, style="italic")
    return fig


for name, fn in [("mechanism_lattice", icml_lattice),
                 ("mechanism_deploy", mlsys_deploy)]:
    fig = fn()
    for d in OUTS:
        fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight",
                    facecolor="white")
        fig.savefig(os.path.join(d, name + ".png"), dpi=180,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name, "->", [os.path.join(d, name + ".pdf") for d in OUTS])
