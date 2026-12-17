"""Figures of the confirmatory evaluation.

  python analysis/plot_final.py hold      # or: test
Writes analysis/out/fig_samplers_<set>.{png,pdf} and analysis/out/fig_mp_<set>.{png,pdf}.
"""
import sys, re, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dpx.stats import load_dir, mean_ci, paired_diff

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
SET = sys.argv[1] if len(sys.argv) > 1 else "hold"
data, meta = load_dir(ROOT / "results" / f"final_{SET}")
NB = 4000
ARCH = {"cnn": "CNN (DP-C)", "trf": "Transformer (DP-T)"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7})


def succ(run):
    return {c: {k: {"score": float(e["score"] >= 1.0)} for k, e in eps.items()} for c, eps in run.items()}


def pt(arch, tag, success=False):
    run = data.get((arch, tag))
    if run is None:
        return None
    return mean_ci(succ(run) if success else run, n_boot=NB)


# ------------------------------------------------------------------ figure 1: score vs steps
def dpt(arch, tag):
    """Paired difference to the 100-step baseline with its bootstrap CI."""
    run, base = data.get((arch, tag)), data.get((arch, "ddpm100"))
    if run is None or base is None:
        return None
    return paired_diff(run, base, n_boot=NB)


FAM = {"ddim_trail": ("DDIM (trailing grid)", "#1f77b4", "o-", -0.03),
       "ddim_lead": ("DDIM (leading grid, upstream default)", "#ff7f0e", "s--", -0.01),
       "dpmpp_trail": ("DPM-Solver++(2M)", "#2ca02c", "^-", 0.01),
       "anc_trail": ("ancestral, strided", "#9467bd", "d:", 0.03)}
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
for ax, arch in zip(axes, ("cnn", "trf")):
    ax.axhline(0, color="k", lw=0.9, label="DDPM, 100 steps (baseline)")
    ax.axhspan(-0.01, 0.01, color="0.9", zorder=0)
    for fam, (label, color, style, jit) in FAM.items():
        pts = []
        for (a, tag) in data:
            mm = re.fullmatch(fam + r"_(\d+)", tag)
            if a == arch and mm and int(mm.group(1)) >= 3:
                pts.append((int(mm.group(1)), *dpt(arch, tag)))
        if not pts:
            continue
        pts.sort()
        n, m, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(n * (1 + jit), m, yerr=[m - lo, hi - m], fmt=style, color=color, label=label, ms=3, lw=1, capsize=1.5)
    g = dpt(arch, "ddim5_s95_e5")
    if g:
        ax.errorbar([5.35], [g[0]], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="*", color="#d62728", ms=6,
                    capsize=1.5, label="DDIM, 5 steps on grid 95$\\to$5")
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 32, 50]); ax.set_xticklabels([3, 5, 10, 20, 32, 50])
    ax.set_xlabel("denoising steps (= NFE per decision)")
    ax.set_title(ARCH[arch]); ax.grid(alpha=0.3)
axes[0].set_ylabel("score $-$ DDPM-100 (paired)")
axes[0].set_ylim(-0.18, 0.03)
axes[1].legend(loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_samplers_{SET}.{ext}", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: model-predictive best-of-K
COL = {"cnn": "#1f77b4", "trf": "#d62728"}
KS = [(1, "k1_tau"), (2, "mp_k2"), (4, "mp_k4"), (8, "mp_k8"), (16, "mp_k16")]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
for j, (success, ylabel) in enumerate(((False, "mean score"), (True, "success rate"))):
    ax = axes[j]
    for arch in ("cnn", "trf"):
        b = pt(arch, "ddpm100", success)
        if b:
            ax.axhspan(b[1], b[2], color=COL[arch], alpha=0.10, zorder=0)
            ax.axhline(b[0], color=COL[arch], lw=0.9, ls="--")
        pts = [(k, *pt(arch, tag, success)) for k, tag in KS if pt(arch, tag, success)]
        if pts:
            k, m, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(k, m, yerr=[m - lo, hi - m], fmt="o-", color=COL[arch], ms=3, lw=1.1, capsize=1.5,
                        label=f"{ARCH[arch]}")
        t1 = pt(arch, "mp_k8_tau1", success)
        if t1:
            ax.errorbar([9.2], [t1[0]], yerr=[[t1[0] - t1[1]], [t1[2] - t1[0]]], fmt="x", color=COL[arch], ms=4, capsize=1.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_xlabel("candidates $K$ (10 steps each, $\\tau$=1.5)")
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
axes[0].plot([], [], "k--", lw=0.9, label="DDPM-100 baseline")
axes[0].plot([], [], "kx", ms=4, label="$K$=8, $\\tau$=1")
axes[0].legend(loc="lower right", fontsize=6.5)
# breadth vs depth at <= 100 NFE
BD = [("ddpm100", "1$\\times$100"), ("mp_k2_n50", "2$\\times$50"), ("mp_k4_n20", "4$\\times$20"),
      ("mp_k8", "8$\\times$10"), ("mp_k16_n5", "16$\\times$5")]
ax = axes[2]
x = np.arange(len(BD))
for arch, off in (("cnn", -0.18), ("trf", 0.18)):
    vals = [pt(arch, tag) for tag, _ in BD]
    for xx, v in zip(x, vals):
        if v:
            ax.bar(xx + off, v[0], 0.34, color=COL[arch], yerr=[[v[0] - v[1]], [v[2] - v[0]]],
                   error_kw={"lw": 0.6, "capsize": 1.2})
ax.set_xticks(x); ax.set_xticklabels([n for _, n in BD])
ax.set_xlabel("candidates $\\times$ steps  ($\\leq$100 NFE per decision)")
ax.set_ylabel("mean score"); ax.set_ylim(0.85, 1.0); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_mp_{SET}.{ext}", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 3: what the reward and the proposals need
from matplotlib.patches import Patch
ABL = [("mp_k8", "best-of-8, simulator reward (main)"), ("mix3_k9", "best-of-9, three seeds mixed"),
       ("mp_k8_dpmpp", "candidates from DPM-Solver++"), ("mp_k8_exec", "look-ahead: executed chunk only"),
       ("mp_k8_tau1", "no tempering ($\\tau$=1)"),
       ("mp_k8_radius12", "model with wrong pusher radius"), ("mp_k8_noise10", "model with 10 px state noise"),
       ("mp_k8_cov", "sparse coverage reward"),
       ("imagine_k8_tau1", "imagined reward, $\\tau$=1"), ("imagine_k8", "imagined reward, $\\tau$=1.5"),
       ("medoid_k8", "no reward (medoid of 8)"), ("k1_tau", "$K$=1 at $\\tau$=1.5"),
       ("rand_k64", "64 random proposals, same reward")]
fig, ax = plt.subplots(figsize=(4.8, 3.5))
y = np.arange(len(ABL))[::-1]
for arch, off in (("cnn", 0.19), ("trf", -0.19)):
    for yy, (tag, _) in zip(y, ABL):
        v = dpt(arch, tag)
        if v is None:
            continue
        ax.barh(yy + off, v[0], 0.36, color=COL[arch], xerr=[[v[0] - v[1]], [v[2] - v[0]]],
                error_kw={"lw": 0.6, "capsize": 1})
ax.axvline(0, color="k", lw=0.7)
ax.set_yticks(y); ax.set_yticklabels([n for _, n in ABL], fontsize=7)
ax.set_xlabel("score $-$ DDPM-100 baseline (paired)")
ax.set_xlim(-0.38, 0.10); ax.grid(alpha=0.3, axis="x")
ax.legend(handles=[Patch(color=COL["cnn"], label=ARCH["cnn"]), Patch(color=COL["trf"], label=ARCH["trf"])],
          loc="upper left", fontsize=6.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_ablation_{SET}.{ext}", dpi=200)
print("saved figures for", SET)
