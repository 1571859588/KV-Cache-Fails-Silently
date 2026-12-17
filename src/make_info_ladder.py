"""Figure: the screening information ladder + the AC-scale proxy artifact.

Panel (a): within-family ranking (Spearman rho_bias) vs information used.
Panel (b): per-channel corr(s_w, k_std) under post- vs pre-RoPE capture.

All numbers from the verified re-evaluation (paper11_v3 §I.2; see VERSIONS.md).
Colors: blue #257de0 = measured-AC/pre-RoPE, orange #f47230 = weight-only
proxy/post-RoPE, gray #666666 = control mark (context, not a series).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "axes.edgecolor": TXT2, "axes.linewidth": 0.6,
    "xtick.color": TXT2, "ytick.color": TXT,
    "text.color": TXT, "pdf.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                              gridspec_kw={"wspace": 0.42})

# ---------------- Panel (a): the information ladder -----------------------
items = [
    ("scalar $\\rho_{act}$ only\n(one number)", -0.095, GRAY, "o", "control"),
    ("coherent logit-error\nratio (weights)", 0.595, ORANGE, "o", ""),
    ("Bennett NSR\n(weights)", 0.643, ORANGE, "o", ""),
    ("gated $M$\n(weights)", 0.659, ORANGE, "o", ""),
    ("gated $M$ + measured\nper-channel AC (1 fwd)", 0.898, BLUE, "o", ""),
    ("\\ + held-out 3B\n(9 models)", 0.824, BLUE, "o", ""),
]
ys = range(len(items))
for y, (label, v, c, mk, tag) in zip(ys, items):
    off = 0.011 if label.startswith("\\ +") else 0  # dodge the cluster overlap
    ax1.plot([0, v], [y, y], color=c, lw=1.2, alpha=0.45, zorder=1)
    ax1.plot(v, y + off, mk, color=c, ms=6.5, mec="white", mew=0.8, zorder=3)
    ax1.annotate(f"{v:+.3f}", (v, y + off), xytext=(0, 5.5),
                 textcoords="offset points", ha="center", fontsize=7,
                 color=TXT, zorder=4)
ax1.axvline(0, color=TXT2, lw=0.7, zorder=0)
ax1.axvline(0.64, color=TXT2, lw=0.7, ls=(0, (4, 3)), zorder=0)
ax1.text(0.64, len(items) - 0.35, " 5% critical value (n=8)", fontsize=6.5,
         color=TXT2, va="top", rotation=90, ha="right")
ax1.set_yticks(list(ys))
ax1.set_yticklabels([i[0] for i in items], fontsize=7)
ax1.set_xlim(-0.35, 1.02)
ax1.set_ylim(-0.6, len(items) - 0.4)
ax1.set_xlabel("within-family rank correlation $\\rho_{bias}$", fontsize=8)
ax1.set_title("(a) What one forward pass buys", fontsize=8.5, loc="left", pad=6)
ax1.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# ---------------- Panel (b): the proxy artifact ----------------------------
models = [
    ("opt-1.3b (no RoPE)", 0.866, 0.866),
    ("Qwen2.5-0.5B", 0.334, 0.868),
    ("Qwen2.5-1.5B", -0.636, 0.200),
    ("Qwen2.5-3B (anomaly)", -0.736, -0.138),
    ("R1-Distill-7B", -0.107, 0.225),
    ("Qwen2-7B-Instruct", -0.182, 0.398),
    ("Qwen2.5-7B-base", -0.255, 0.318),
    ("Qwen2.5-7B-Instruct", -0.255, 0.316),
]
ys = range(len(models))
for y, (name, post, pre) in zip(ys, models):
    ax2.plot([post, pre], [y, y], color=TXT2, lw=1.0, alpha=0.6, zorder=1)
    ax2.plot(post, y, "o", color=ORANGE, ms=6, mec="white", mew=0.8, zorder=3)
    ax2.plot(pre, y, "o", color=BLUE, ms=6, mec="white", mew=0.8, zorder=3)
    va = "bottom" if post >= pre else "top"
    ax2.annotate(f"{post:+.2f}", (post, y), xytext=(0, 6.5 if va == "bottom" else -7.5),
                 textcoords="offset points", ha="center", fontsize=6.5, color=ORANGE)
    ax2.annotate(f"{pre:+.2f}", (pre, y), xytext=(0, 6.5),
                 textcoords="offset points", ha="center", fontsize=6.5, color=BLUE)
ax2.axvline(0, color=TXT2, lw=0.7, zorder=0)
ax2.set_yticks(list(ys))
ax2.set_yticklabels([m[0] for m in models], fontsize=7)
ax2.set_xlim(-1.0, 1.15)
ax2.set_ylim(-0.7, len(models) - 0.2)
ax2.set_xlabel("per-channel corr$(\\|W_k[d,:]\\|_2,\\ k_{std})$", fontsize=8)
ax2.set_title("(b) The weight proxy vs the measured scale", fontsize=8.5,
              loc="left", pad=6)
ax2.text(-0.97, len(models) - 0.55, "post-RoPE capture", fontsize=7, color=ORANGE,
         ha="left", va="top")
ax2.text(1.12, len(models) - 0.55, "pre-RoPE capture", fontsize=7, color=BLUE,
         ha="right", va="top")
ax2.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

fig.savefig("figs/predictor/info_ladder.pdf", bbox_inches="tight")
fig.savefig("figs/predictor/info_ladder.png", dpi=220, bbox_inches="tight")
print("saved figs/predictor/info_ladder.{pdf,png}")
