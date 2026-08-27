"""
Figure 4.6 - Early-stopped vs budget-forced accuracy, System B (iterative), MuSiQue.

Data source: Appendix C.8 (verified termination table). Solid = early self-termination
(the routing step elects to answer, n_steps < 5); hatched = budget-forced (n_steps = 5).
Style matches make_figure_4_2.py (model-keyed Okabe-Ito palette, hatch convention).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR = {"DeepSeek-V3": "#0072B2", "Qwen3-32B": "#E69F00", "Nova Lite": "#009E73"}
models = ["DeepSeek-V3", "Qwen3-32B", "Nova Lite"]
early  = {"DeepSeek-V3": 0.839, "Qwen3-32B": 0.706, "Nova Lite": 0.577}
forced = {"DeepSeek-V3": 0.429, "Qwen3-32B": 0.292, "Nova Lite": 0.224}
early_rate = {"DeepSeek-V3": "20.7%", "Qwen3-32B": "56.7%", "Nova Lite": "34.7%"}

fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
fig.patch.set_facecolor("white")

x = np.arange(len(models))
w = 0.34
for i, m in enumerate(models):
    b1 = ax.bar(x[i] - w/2 - 0.01, early[m], width=w, color=COLOR[m],
                edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x[i] + w/2 + 0.01, forced[m], width=w, color=COLOR[m],
                edgecolor="black", linewidth=0.5, hatch="///")
    ax.annotate(f"{early[m]:.3f}", xy=(x[i] - w/2 - 0.01, early[m]), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=8, color="#1a1a1a")
    ax.annotate(f"{forced[m]:.3f}", xy=(x[i] + w/2 + 0.01, forced[m]), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=8, color="#1a1a1a")

ax.set_xticks(x)
ax.set_xticklabels([f"{m}\n(early-stop rate {early_rate[m]})" for m in models], fontsize=8.5)
ax.set_ylabel("Containment accuracy", fontsize=10)
ax.set_ylim(0, 0.95)
ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_axisbelow(True)

solid_patch = plt.Rectangle((0, 0), 1, 1, facecolor="#888888", edgecolor="black", linewidth=0.5)
hatch_patch = plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black",
                            linewidth=0.5, hatch="///")
ax.legend([solid_patch, hatch_patch],
          ["Early self-termination (n_steps < 5)", "Budget-forced (n_steps = 5)"],
          loc="upper right", fontsize=8, frameon=False)

fig.text(0.01, 0.01,
         "Early self-termination beats budget-forced answering by 20-61 accuracy points in every "
         "cell (B-minus cells show the same pattern; Appendix C).",
         fontsize=6.5, color="#444444", ha="left")

fig.tight_layout(rect=[0, 0.05, 1, 1])
out = "figure_4_6_termination.png"
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
print(f"wrote {out}")
