"""Binade-interaction map figure: probe PPL vs DC scale alpha
(keys-only e4m3, no protection). Log-y; shows the non-monotonic,
three-order-of-magnitude destructiveness and the optimally
destructive placement near alpha ~ 1.4."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

for f in ["/usr/share/fonts/truetype/arimo/Arimo-Regular.ttf",
          "/usr/share/fonts/truetype/arimo/Arimo-Bold.ttf"]:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.family"] = "Arimo"
plt.rcParams["axes.linewidth"] = 0.6

ALPHA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
PPL = [15.89, 7.99, 7.12, 6.46, 55.05, 4565.6, 29812.7, 3755.1]

fig, ax = plt.subplots(figsize=(4.3, 2.9), dpi=300)
ax.plot(ALPHA, PPL, "o-", color="#c05621", lw=1.0, ms=4.5,
        mfc="#c05621", mec="white", mew=0.5, zorder=3)
ax.set_yscale("log")
ax.set_xlabel(r"DC-offset scale $\alpha$  (keys quantized at e4m3, no protection)",
              fontsize=8)
ax.set_ylabel("probe PPL", fontsize=8)
ax.set_title("Destructiveness depends on where the DC-shifted\ndistribution sits in the e4m3 binade lattice",
             fontsize=8.5, pad=6)
ax.tick_params(labelsize=7, width=0.6, length=3)
ax.set_ylim(3, 2e5)
ax.grid(True, which="major", axis="y", lw=0.4, color="#e2e8f0", zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# annotations
ax.annotate("native cliff\n($\\alpha=1$, PPL 55)", xy=(1.0, 55.05),
            xytext=(0.62, 300), fontsize=6.5, color="#2d3748",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#718096"))
ax.annotate("optimally destructive placement\n($\\alpha=1.5$, PPL $3.0\\times10^{4}$)",
            xy=(1.5, 29812), xytext=(1.02, 75000), fontsize=6.5,
            color="#c05621", ha="left",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#c05621"))
ax.annotate("recovering as the offset\nleaves the dense binades",
            xy=(2.0, 3755), xytext=(1.60, 170), fontsize=6.5,
            color="#2d3748",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#718096"))
ax.axhline(4.93, color="#2f855a", lw=0.8, ls="--", zorder=2)
ax.text(1.98, 6.0, "BF16 baseline (4.93)", fontsize=6.5,
        color="#2f855a", ha="right")

fig.tight_layout(pad=0.4)
D = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper6/latex/figs/"
fig.savefig(D + "binade_map.pdf")
fig.savefig(D + "binade_map.png")
print("SAVED")
