"""
Figure 4.5 - Containment accuracy by hop count, hybrid systems, DeepSeek-V3, MuSiQue.

Data source: Appendix C.2 (verified per-hop table); n = 78 / 45 / 27 by stratum.
Style matches make_figure_4_2.py (Okabe-Ito palette, 300 dpi, white bg).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"A": "#0072B2", "B": "#E69F00", "F": "#009E73", "F-seq": "#CC79A7"}
MARKER = {"A": "o", "B": "s", "F": "^", "F-seq": "D"}

hops = [2, 3, 4]
data = {  # Appendix C.2, DeepSeek-V3, hybrid systems
    "A":     [0.538, 0.444, 0.407],
    "B":     [0.577, 0.533, 0.296],
    "F":     [0.500, 0.444, 0.333],
    "F-seq": [0.577, 0.422, 0.296],
}

fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
fig.patch.set_facecolor("white")

for sys_name, vals in data.items():
    ax.plot(hops, vals, color=COLOR[sys_name], marker=MARKER[sys_name],
            markersize=6, linewidth=2, label=sys_name,
            markeredgecolor="black", markeredgewidth=0.4)

# direct labels at the right end, nudged to avoid collision (B and F-seq tie at 0.296)
end_nudge = {"A": 0.0, "B": 0.012, "F": 0.0, "F-seq": -0.020}
for sys_name, vals in data.items():
    ax.annotate(sys_name, xy=(4, vals[-1]), xytext=(4.06, vals[-1] + end_nudge[sys_name]),
                fontsize=8.5, color="#1a1a1a", va="center")

ax.set_xticks(hops)
ax.set_xticklabels(["2-hop\n(n=78)", "3-hop\n(n=45)", "4-hop\n(n=27)"], fontsize=9)
ax.set_xlim(1.85, 4.45)
ax.set_ylabel("Containment accuracy", fontsize=10)
ax.set_ylim(0.25, 0.62)
ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=8, frameon=False, title="System", title_fontsize=8)

fig.text(0.01, 0.01,
         "Accuracy declines with hop depth for every system; the 4-hop stratum (n=27) is small "
         "and per-stratum differences there are indicative only (Appendix C).",
         fontsize=6.5, color="#444444", ha="left")

fig.tight_layout(rect=[0, 0.05, 1, 1])
out = "figure_4_5_hop_depth.png"
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
print(f"wrote {out}")
