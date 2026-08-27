"""
Figure 4.7 - Accuracy by rank of the deepest needed gold passage, complete-evidence runs.

Data source: Appendix C.3 (verified position-sensitivity table); pooled across all
8 systems x 3 models, complete-evidence runs only (all gold present in the top-20
context), n = 1,791. Single series -> one hue, no legend (title carries identity).
Style matches make_figure_4_2.py.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

buckets = ["1–5", "6–10", "11–15", "16–20"]
acc = [0.727, 0.582, 0.472, 0.469]
ns = [726, 534, 307, 224]

fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)
fig.patch.set_facecolor("white")

x = np.arange(len(buckets))
bars = ax.bar(x, acc, width=0.62, color="#0072B2", edgecolor="black", linewidth=0.5)
for xi, a, n in zip(x, acc, ns):
    ax.annotate(f"{a:.3f}", xy=(xi, a), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=8.5, color="#1a1a1a")
    ax.annotate(f"n={n}", xy=(xi, 0.015), ha="center", fontsize=7.5, color="white")

ax.set_xticks(x)
ax.set_xticklabels(buckets, fontsize=9)
ax.set_xlabel("Context rank of the deepest needed gold passage", fontsize=9.5)
ax.set_ylabel("Containment accuracy", fontsize=10)
ax.set_ylim(0, 0.82)
ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_axisbelow(True)

fig.text(0.01, 0.01,
         "Complete-evidence runs only (every required gold passage in the top-20 context), pooled "
         "across all systems and models. Position is reranker-assigned, so the finding is "
         "correlational (§4.7).",
         fontsize=6.5, color="#444444", ha="left")

fig.tight_layout(rect=[0, 0.055, 1, 1])
out = "figure_4_7_position.png"
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
print(f"wrote {out}")
