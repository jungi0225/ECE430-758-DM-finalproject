"""Figure 3 of the report: where should the denoising budget of one decision go?

  python analysis/fig_budget.py [hold|test]      -> paper/figs/fig_budget.pdf   (hold is the default)

Reads analysis/out/final_summary.json (written by analysis/final_summary.py); nothing is recomputed.
(a) depth alone: one sample from an N-step DPM-Solver++(2M), paired difference to DDPM-100
(b) breadth: best of K candidates of 10 DDIM steps each, ranked by the model look-ahead
(c) fixed budget of at most 100 denoiser evaluations: candidates x steps
"""
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper_style import HERE, INK, INK2, GRID, AXIS, SURF, COL, NAME, TEXT_WIDTH, clean, panel_title, errdot, save

SET = sys.argv[1] if len(sys.argv) > 1 else "hold"
S = json.loads((HERE / "out" / "final_summary.json").read_text())[SET]
ARCHS = ("cnn", "trf")

fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.42))
fig.subplots_adjust(left=0.085, right=0.992, top=0.865, bottom=0.275, wspace=0.42)

# ---------------------------------------------------------------- (a) depth alone
ax = axes[0]
clean(ax)
STEPS = [5, 10, 20, 32]
ax.axhspan(-0.01, 0.01, color=GRID, zorder=0, lw=0)
ax.axhline(0, color=INK2, lw=0.7, zorder=1)
for arch, dodge in zip(ARCHS, (0.955, 1.047)):
    r = [S[arch][f"dpmpp_trail_{n}"] for n in STEPS]
    x = np.array(STEPS) * dodge
    ax.plot(x, [q["diff"] for q in r], "-", color=COL[arch], lw=1.1, zorder=3)
    for xx, q in zip(x, r):
        errdot(ax, xx, q["diff"], *q["diff_ci"], COL[arch])
ax.set_xscale("log")
ax.set_xticks(STEPS); ax.set_xticklabels([str(n) for n in STEPS]); ax.minorticks_off()
ax.set_xlim(4.1, 39)
ax.set_ylim(-0.075, 0.034); ax.set_yticks([-0.06, -0.04, -0.02, 0, 0.02])
ax.set_yticklabels(["−0.06", "−0.04", "−0.02", "0", "+0.02"])
ax.set_xlabel("denoising steps N (= NFE)")
ax.set_ylabel("score − DDPM-100")
ax.text(4.35, 0.0125, "±0.01 margin", fontsize=6.2, color=INK2, va="bottom", ha="left")
panel_title(ax, "a", "depth alone: 1 sample, N steps")
ax.legend(handles=[Line2D([], [], color=COL[a], lw=1.1, marker="o", ms=4.4, mec=SURF, mew=0.7, label=NAME[a]) for a in ARCHS],
          loc="lower right", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25, handletextpad=0.5)

# ---------------------------------------------------------------- (b) breadth at 10 steps
ax = axes[1]
clean(ax)
KS = [(1, "k1_tau"), (2, "mp_k2"), (4, "mp_k4"), (8, "mp_k8"), (16, "mp_k16")]
base = [S[a]["ddpm100"]["mean"] for a in ARCHS]
ax.axhline(float(np.mean(base)), color=INK2, lw=0.7, zorder=1)
ax.text(17.5, float(np.mean(base)) - 0.012, "DDPM-100", fontsize=6.2, color=INK2, va="top", ha="right")
for arch, dodge in zip(ARCHS, (0.955, 1.047)):
    r = [S[arch][t] for _, t in KS]
    x = np.array([k for k, _ in KS]) * dodge
    ax.plot(x, [q["mean"] for q in r], "-", color=COL[arch], lw=1.1, zorder=3)
    for xx, q in zip(x, r):
        errdot(ax, xx, q["mean"], *q["ci"], COL[arch])
ax.set_xscale("log", base=2)
ax.set_xticks([k for k, _ in KS]); ax.set_xticklabels([f"{k}\n{10 * k}" for k, _ in KS]); ax.minorticks_off()
ax.set_xlim(0.8, 20)
ax.set_ylim(0.70, 1.005); ax.set_yticks([0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("candidates K  (2nd row: NFE)", labelpad=1.5)
ax.set_ylabel("mean score", labelpad=2)
ax.annotate("no selection:\nτ = 1.5 alone hurts", xy=(1.12, 0.752), xytext=(1.75, 0.775), fontsize=6.2, color=INK,
            va="center", ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=2))
panel_title(ax, "b", "breadth: best of K × 10 steps")

# ---------------------------------------------------------------- (c) fixed budget
ax = axes[2]
clean(ax)
BD = [("ddpm100", "1×100"), ("mp_k2_n50", "2×50"), ("mp_k4_n20", "4×20"), ("mp_k8", "8×10"), ("mp_k16_n5", "16×5")]
xs = np.arange(len(BD))
for arch, off in zip(ARCHS, (-0.11, 0.11)):
    r = [S[arch][t] for t, _ in BD]
    ax.plot(xs + off, [q["mean"] for q in r], "-", color=COL[arch], lw=1.1, zorder=3)
    for xx, q in zip(xs + off, r):
        errdot(ax, xx, q["mean"], *q["ci"], COL[arch])
ax.set_xticks(xs); ax.set_xticklabels([n for _, n in BD])
ax.set_xlim(-0.45, len(BD) - 0.55)
ax.set_ylim(0.895, 1.002); ax.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
ax.set_xlabel("candidates × steps")
ax.set_ylabel("mean score", labelpad=2)
panel_title(ax, "c", "fixed budget: ≤ 100 NFE")

save(fig, "fig_budget" if SET == "hold" else f"fig_budget_{SET}")
for arch in ARCHS:
    print(arch, "depth:", [round(S[arch][f"dpmpp_trail_{n}"]["diff"], 4) for n in STEPS],
          "| K:", [round(S[arch][t]["mean"], 4) for _, t in KS], "| budget:", [round(S[arch][t]["mean"], 4) for t, _ in BD])
