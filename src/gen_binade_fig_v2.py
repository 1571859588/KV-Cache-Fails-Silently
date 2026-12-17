"""Binade-interaction map v2 (correct DC axis: per-channel token-mean).
Two panels: (a) PPL vs alpha for e4m3/e5m2 over the fine grid, log-y;
(b) zoom of the onset edge [0.96, 1.01] showing the benign window
flanking the native point for e4m3 and the unlucky window for e5m2."""
import csv, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

for f in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.family"] = "Liberation Sans"
plt.rcParams["axes.linewidth"] = 0.6

R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results"
rows = [json.loads(l) for l in open(R + "/exp10_binade_theory2.jsonl")]
edge = [json.loads(l) for l in open(R + "/exp10_binade_edge.jsonl")]


def curve(rs, fmt, lo=None, hi=None):
    pts = sorted([(r["alpha"], max(r["nll"], 0)) for r in rs
                  if r.get("fmt") == fmt
                  and (lo is None or lo <= r["alpha"] <= hi)])
    return [p[0] for p in pts], [p[1] for p in pts]


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), dpi=300)

ax = axes[0]
for fmt, color, label in [("e4m3", "#c05621", "e4m3 (3-bit mantissa)"),
                          ("e5m2", "#2b6cb0", "e5m2 (2-bit mantissa)")]:
    xs, ys = curve(rows, fmt)
    ax.plot(xs, ys, "o-", color=color, lw=1.0, ms=3.2, label=label,
            mec="white", mew=0.4, zorder=3)
ax.axvline(1.0, color="#718096", lw=0.7, ls=":", zorder=2)
ax.annotate("native", xy=(1.0, 2.6e-1), fontsize=6.5, color="#4a5568",
            ha="center")
ax.set_yscale("log")
ax.set_xlabel(r"DC scale $\alpha$", fontsize=8)
ax.set_ylabel("probe NLL", fontsize=8)
ax.set_title("(a) Destructiveness vs DC placement", fontsize=8.5)
ax.legend(fontsize=6.8, frameon=False, loc="upper left")
ax.tick_params(labelsize=7)

ax = axes[1]
for fmt, color in [("e4m3", "#c05621"), ("e5m2", "#2b6cb0")]:
    xs, ys = curve(edge, fmt)
    ax.plot(xs, ys, "o-", color=color, lw=1.0, ms=3.6,
            mec="white", mew=0.4, zorder=3)
ax.axvline(1.0, color="#718096", lw=0.7, ls=":", zorder=2)
ax.set_yscale("log")
ax.set_xlabel(r"DC scale $\alpha$ (onset edge)", fontsize=8)
ax.set_ylabel("probe NLL", fontsize=8)
ax.set_title("(b) Benign windows flank the cliff", fontsize=8.5)
ax.tick_params(labelsize=7)

fig.tight_layout(pad=0.4)
fig.savefig("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
            "papers/paper6/latex/figs/binade_map.pdf")
print("saved")
