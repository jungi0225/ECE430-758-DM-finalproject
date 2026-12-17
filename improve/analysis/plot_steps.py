"""Score vs number of denoising steps for each sampler family (one panel per architecture).

  python analysis/plot_steps.py results/dev_r1 [results/dev_base] out.png
"""
import sys, re, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dpx.stats import load_dir, mean_ci

dirs, out = sys.argv[1:-1], sys.argv[-1]
data = {}
for d in dirs:
    dd, _ = load_dir(d)
    data.update(dd)
FAM = {"ddim_trail": ("DDIM, trailing", "#1f77b4", "o-"),
       "ddim_lead": ("DDIM, leading (upstream default)", "#ff7f0e", "s--"),
       "dpmpp_trail": ("DPM-Solver++(2M), trailing", "#2ca02c", "^-"),
       "anc_trail": ("ancestral (DDIM eta=1), trailing", "#9467bd", "d:")}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, arch, name in zip(axes, ("cnn", "trf"), ("CNN (DP-C)", "Transformer (DP-T)")):
    if (arch, "ddpm100") in data:
        m, lo, hi = mean_ci(data[(arch, "ddpm100")], n_boot=4000)
        ax.axhspan(lo, hi, color="0.85", zorder=0)
        ax.axhline(m, color="k", lw=1, label="DDPM, 100 steps (baseline)")
    for fam, (label, color, style) in FAM.items():
        pts = []
        for (a, tag), run in data.items():
            mm = re.fullmatch(fam + r"_(\d+)", tag)
            if a == arch and mm:
                pts.append((int(mm.group(1)), *mean_ci(run, n_boot=4000)))
        if not pts:
            continue
        pts.sort()
        n, m, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(n, m, yerr=[m - lo, hi - m], fmt=style, color=color, label=label, ms=4, lw=1.2, capsize=2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 4, 5, 8, 10, 16, 20, 50, 100])
    ax.set_xticklabels([1, 2, 3, 4, 5, 8, 10, 16, 20, 50, 100])
    ax.set_xlabel("denoiser evaluations per decision")
    ax.set_title(name)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("mean score")
axes[0].set_ylim(0.0, 1.0)
axes[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(out, dpi=160)
print("saved", out)
