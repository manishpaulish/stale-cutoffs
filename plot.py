"""Draws results.png from results_sum.json."""
import json, numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
x = json.load(open("results_sum.json"))["reuse"]["0.2"]; E, lo, hi = (np.array(x[k]) * 100 for k in ("err", "lo", "hi"))
nm = ["21B", "84B", "336B", "1.3T", "4T", "final"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]), layout="constrained")
M = E[:, :, 0]; im = a.imshow(M, cmap="RdBu_r", vmin=0, vmax=40)
for i in range(6):
    for j in range(6): a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="white" if abs(M[i, j] - 20) > 13 else "black")
a.set_xticks(range(6), nm); a.set_yticks(range(6), nm); a.tick_params(length=0); a.spines[:].set_visible(False)
a.set_xlabel("Checkpoint that answers (tokens trained)"); a.set_ylabel("Checkpoint that set the cut-off")
fig.colorbar(im, ax=a, shrink=.8, ticks=[0, 10, 20, 30, 40]).set_label("Wrong among answered, SciQ (%)\nlimit = 20")
for k, (l, c, m) in enumerate([("SciQ (cut-off set here)", "#0072B2", "o"), ("ARC-Easy", "#B45F06", "s"), ("OpenBookQA", "#555555", "^")]):
    y, l0, h0 = (np.array([Z[i, i, k] for i in range(1, 6)]) for Z in (E, lo, hi))
    b.errorbar(np.arange(1, 6) + (k - 1) * .08, y, yerr=[y - l0, h0 - y], color=c, marker=m, ms=4.5, lw=1.3, elinewidth=1, label=l)
b.axhline(20, color="black", lw=.9, ls="--", zorder=0); b.text(5.3, 1.5, "dashed: promised limit, 20%", ha="right", fontsize=7)
b.set_xticks(range(1, 6), nm[1:]); b.set_xlim(.6, 5.4); b.set_ylim(0, 100); b.set_xlabel("Checkpoint (tokens trained)"); b.set_ylabel("Wrong among answered (%)")
b.legend(loc="upper right", bbox_to_anchor=(1, .68)); a.set_title("a", loc="left", fontweight="bold", x=-.2); b.set_title("b", loc="left", fontweight="bold", x=-.12)
fig.savefig("results.png", dpi=300)
