"""Figure: radial/tangential geometry + within-pair co-allocation census.

Panel (a): schematic of the 2D rotation plane for a channel pair under
half-split RoPE — DC direction, radial vs tangential residual components.
Panel (b): per-model within-pair alignment (the census that separates
the anomalously safe 0.5B from the cliff family).

All alignment values independently recomputed from the caches with the
measured pre-RoPE AC scale (see review_r7.md, review_r8.md).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BLUE, ORANGE, GRAY, DARK = "#257de0", "#f47230", "#666666", "#0f4a96"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "axes.edgecolor": TXT2, "axes.linewidth": 0.6,
    "xtick.color": TXT2, "ytick.color": TXT,
    "text.color": TXT, "pdf.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7),
                              gridspec_kw={"wspace": 0.38, "width_ratios": [1, 1.5]})

# ============ Panel (a): the 2D rotation plane ============
ax1.set_xlim(-1.6, 1.6); ax1.set_ylim(-1.6, 1.6)
ax1.set_aspect("equal")
ax1.axis("off")

# grid lines (lattice)
for r in (0.4, 0.8, 1.2):
    ax1.add_patch(mpatches.Circle((0, 0), r, fill=False, ec=GRID, lw=0.4, ls=":"))

# DC direction (radial) — from origin at angle 30°
theta = np.radians(30)
dc = np.array([np.cos(theta), np.sin(theta)])
ax1.annotate("", xy=1.35 * dc, xytext=-0.2 * dc,
             arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.6))
ax1.text(1.38 * dc[0], 1.38 * dc[1] + 0.06, "DC\n(radial)", fontsize=7,
         color=DARK, ha="left", va="center")

# tangential direction (perpendicular to DC)
tang = np.array([-np.sin(theta), np.cos(theta)])
ax1.annotate("", xy=0.9 * tang + 0.6 * dc, xytext=0.6 * dc,
             arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6))
ax1.text(0.68 * dc[0] + 0.95 * tang[0], 0.68 * dc[1] + 0.95 * tang[1] + 0.07,
         "tangential\n(benign)", fontsize=7, color=ORANGE, ha="center")

# the key point: on the lattice
kp = 0.65 * dc
ax1.plot(*kp, "o", color=DARK, ms=6, mec="white", mew=0.8, zorder=4)
ax1.text(kp[0] - 0.12, kp[1] - 0.16, "$(b_d, b_{p})$", fontsize=7, color=DARK, ha="right")

# residual pair rotating with the key
for ang in (0, 50, 100, 150):
    th2 = theta + np.radians(ang)
    rad2 = np.array([np.cos(th2), np.sin(th2)])
    p = kp + 0.28 * rad2
    ax1.plot(*p, "s", color=ORANGE if ang > 0 else DARK, ms=3.5, alpha=0.5 + ang / 300, zorder=3)

ax1.text(0, -1.45, "pair $(d,\\,\\mathrm{pair}(d))$ rotation plane\n"
        "residual rotates rigidly with the key",
        fontsize=6.5, color=TXT2, ha="center", va="bottom", linespacing=1.4)
ax1.set_title("(a) Radial vs tangential", fontsize=8.5, loc="left", pad=4)

# ============ Panel (b): the co-allocation census ============
data = [
    ("Qwen2-7B", 0.511, 2.498, "cliff"),
    ("Qwen2.5-7B", 0.467, 2.408, "cliff"),
    ("2.5-7B-base", 0.457, 1.909, "cliff"),
    ("R1-Distill", 0.443, 0.675, "cliff"),
    ("bloom", 0.507, 0.156, "mild"),
    ("glm-4-9b", 0.529, 0.135, "mild"),
    ("1.5B", 0.428, 0.104, "mild"),
    ("pythia-2.8b", 0.401, 0.168, "mild"),
    ("Qwen1.5-7B", 0.599, 0.003, "safe"),
    ("0.5B", 0.066, 0.013, "safe"),
    ("opt-1.3b", 0.074, -0.003, "safe"),
]
COLORS = {"cliff": ORANGE, "mild": "#e8b88a", "safe": BLUE}
names = [d[0] for d in data]
vals = [d[1] for d in data]
cols = [COLORS[d[3]] for d in data]
ys = range(len(data))
bars = ax2.barh(list(ys), vals, color=cols, height=0.62, edgecolor="white", lw=0.5, zorder=3)
ax2.axvline(0, color=TXT2, lw=0.7, zorder=2)
for y, v in zip(ys, vals):
    ax2.text(v + 0.012, y, f"{v:+.3f}", va="center", fontsize=6.5, color=TXT, zorder=4)
ax2.set_yticks(list(ys))
ax2.set_yticklabels(names, fontsize=7)
ax2.set_xlabel("within-pair alignment of DC share $\\times$ variance share", fontsize=7.5)
ax2.set_xlim(0, 0.72)
ax2.set_ylim(-0.6, len(data) - 0.3)
ax2.set_title("(b) The co-allocation census", fontsize=8.5, loc="left", pad=4)
ax2.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
# legend
handles = [mpatches.Patch(color=ORANGE, label="cliff"),
           mpatches.Patch(color="#e8b88a", label="mild"),
           mpatches.Patch(color=BLUE, label="safe")]
ax2.legend(handles=handles, loc="lower right", fontsize=6.5, frameon=False,
           handlelength=1.0, handleheight=0.8, borderaxespad=0.2)
ax2.annotate("0.5B: the lone\nlow-alignment\noutlier", xy=(0.066, 9.0),
             xytext=(0.18, 8.2), fontsize=6.5, color=DARK,
             arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7),
             ha="left", va="center")

fig.savefig("figs/predictor/radial_geometry.pdf", bbox_inches="tight")
fig.savefig("figs/predictor/radial_geometry.png", dpi=220, bbox_inches="tight")
print("saved figs/predictor/radial_geometry.{pdf,png}")
