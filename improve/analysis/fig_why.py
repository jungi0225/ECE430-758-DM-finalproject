"""Figure 4 of the report: ablations of the planner, and why the policy's own imagination cannot supply the reward.

  python analysis/fig_why.py [hold|test]      -> paper/figs/fig_why.pdf   (hold is the default)

(a) paired score difference to DDPM-100 for variants of the reward and of the proposals
    (analysis/out/final_summary.json)
(b) imagined vs true change of the block-goal distance for the CNN policy's candidates
    (results/diag/imagination.npy, written by analysis/imagination_diag.py; development states)
"""
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper_style import HERE, ROOT, INK, INK2, GRID, AXIS, SURF, BLUE, MUTED, COL, NAME, TEXT_WIDTH, clean, errdot, save

SET = sys.argv[1] if len(sys.argv) > 1 else "hold"
S = json.loads((HERE / "out" / "final_summary.json").read_text())[SET]
ARCHS = ("cnn", "trf")

ROWS = [
    ("head", "reward that ranks the 8 candidates"),
    ("mp_k8", "look-ahead in the model (main method)"),
    ("mp_k8_radius12", "model with a wrong pusher radius (12 px)"),
    ("mp_k8_noise10", "model fed with 10 px keypoint noise"),
    ("mp_k8_exec", "look-ahead over the 8 executed actions only"),
    ("mp_k8_cov", "sparse reward: coverage instead of distance"),
    ("imagine_k8_tau1", "the policy's own predicted keypoints (τ = 1)"),
    ("medoid_k8", "none: medoid of the candidates"),
    ("head", "proposals that are ranked"),
    ("mp_k8_tau1", "no tempering (τ = 1)"),
    ("mp_k8_dpmpp", "DPM-Solver++ instead of DDIM"),
    ("mix3_k9", "3 candidates from each training seed"),
    ("rand_k64", "64 random straight-line chunks"),
]
XLO, XHI = -0.215, 0.105
ROW_H = 0.100                                    # inches per row
Hfig = 0.36 + ROW_H * len(ROWS) + 0.16
fig = plt.figure(figsize=(TEXT_WIDTH, Hfig))
LAB = 2.02                                       # width of the label column (inches)
axF = fig.add_axes([LAB / TEXT_WIDTH, 0.36 / Hfig, 1.42 / TEXT_WIDTH, ROW_H * len(ROWS) / Hfig])
axS = fig.add_axes([4.02 / TEXT_WIDTH, 0.36 / Hfig, 1.40 / TEXT_WIDTH, (ROW_H * len(ROWS) - 0.02) / Hfig])

# ---------------------------------------------------------------- (a) forest plot
ax = axF
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x")
ax.set_xlim(XLO, XHI); ax.set_ylim(len(ROWS) - 0.5, -0.5)
ax.set_yticks([])
ax.set_xticks([-0.2, -0.1, 0, 0.1]); ax.set_xticklabels(["−0.2", "−0.1", "0", "+0.1"])
ax.axvline(0, color=INK2, lw=0.7, zorder=1)
ax.set_xlabel("score − DDPM-100 (paired, 95% CI)", labelpad=2.5)
tr = ax.get_yaxis_transform()                    # x in axes fraction, y in data
x_lab = -LAB / 1.42 + 0.012
for i, (tag, label) in enumerate(ROWS):
    if tag == "head":
        ax.text(x_lab, i + 0.08, label, transform=tr, fontsize=6.4, color=INK2, va="center", ha="left", fontstyle="italic")
        continue
    ax.text(x_lab + 0.03, i, label, transform=tr, fontsize=6.6, color=INK, va="center", ha="left",
            fontweight="bold" if tag == "mp_k8" else "normal")
    for arch, off in zip(ARCHS, (-0.17, 0.17)):
        r = S[arch].get(tag)
        if r is None:
            continue
        d, (lo, hi) = r["diff"], r["diff_ci"]
        if d < XLO:                              # off the scale: arrow at the edge, value printed outside
            ax.annotate("", xy=(XLO + 0.004, i + off), xytext=(XLO + 0.05, i + off),
                        arrowprops=dict(arrowstyle="-|>", color=COL[arch], lw=1.0, mutation_scale=5, shrinkA=0, shrinkB=0))
            ax.text(XLO - 0.006, i + off + 0.05, f"{d:+.2f}".replace("-", "−"), fontsize=6.0, color=INK, va="center", ha="right")
        else:
            errdot(ax, i + off, d, max(lo, XLO), hi, COL[arch], ms=3.6, lw=0.9, horizontal=True)
fig.text(0.004, 1 - 0.012 / Hfig, "(a)", fontsize=7.6, fontweight="bold", color=INK, va="top", ha="left")
fig.text(0.036, 1 - 0.012 / Hfig, "ablations of the planner", fontsize=7.6, color=INK, va="top", ha="left")
ax.legend(handles=[Line2D([], [], color=COL[a], lw=0.9, marker="o", ms=3.6, mec=SURF, mew=0.7, label=NAME[a]) for a in ARCHS],
          loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0,
          borderaxespad=0.0, handletextpad=0.4)

# ---------------------------------------------------------------- (b) imagination
A = np.load(ROOT / "results" / "diag" / "imagination.npy")      # (decisions, K, 5): now, true, imagined, re1, re4
R = json.loads((ROOT / "results" / "diag" / "imagination.json").read_text())
cur, true, imag = A[..., 0], A[..., 1], A[..., 2]
dt, di = true - cur, imag - cur
pick = imag.argmin(1)
ar = np.arange(len(A))
ax = axS
clean(ax, grid=None)
ax.grid(True)
LIM = (-62, 32)
ax.plot(LIM, LIM, "-", color=INK2, lw=0.7, zorder=2)
ax.scatter(dt.ravel(), di.ravel(), s=1.3, color=MUTED, alpha=0.25, lw=0, zorder=3)
ax.scatter(dt[ar, pick], di[ar, pick], s=1.9, color=BLUE, alpha=0.6, lw=0, zorder=4)
ax.set_xlim(*LIM); ax.set_ylim(*LIM); ax.set_aspect("equal")
outside = float(np.mean((dt < LIM[0]) | (dt > LIM[1]) | (di < LIM[0]) | (di > LIM[1])))    # points that the axes cut off
(HERE / "out" / "fig_why.json").write_text(json.dumps({"scatter_limits_px": LIM, "scatter_points_outside_axes": outside}, indent=1))
ax.set_xticks([-60, -40, -20, 0, 20]); ax.set_yticks([-60, -40, -20, 0, 20])
ax.set_xticklabels(["−60", "−40", "−20", "0", "20"]); ax.set_yticklabels(["−60", "−40", "−20", "0", "20"])
ax.set_xlabel("true change of goal distance (px)", labelpad=2.5)
ax.set_ylabel("imagined change (px)", labelpad=1.5)
ax.annotate("block does not move,\nprogress is imagined", xy=(0.5, -40), xytext=(-59, -51), fontsize=6.2, color=INK,
            va="center", ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=1.5),
            bbox=dict(boxstyle="round,pad=0.1", fc=SURF, ec="none", alpha=0.85), zorder=10)
ax.text(13, 26.5, "y = x", fontsize=6.2, color=INK2, va="center", ha="right")
ax.legend(handles=[Line2D([], [], color=MUTED, lw=0, marker="o", ms=3.0, label="all candidates"),
                   Line2D([], [], color=BLUE, lw=0, marker="o", ms=3.0, label="picked by imagination")],
          loc="upper left", bbox_to_anchor=(0.0, 0.985), handlelength=0.8, labelspacing=0.2,
          borderaxespad=0.0, handletextpad=0.2)
b = axS.get_position()
fig.text(b.x0 - 0.075, 1 - 0.012 / Hfig, "(b)", fontsize=7.6, fontweight="bold", color=INK, va="top", ha="left")
fig.text(b.x0 - 0.043, 1 - 0.012 / Hfig, "imagined vs. true progress (CNN)", fontsize=7.6, color=INK, va="top", ha="left")

save(fig, "fig_why" if SET == "hold" else f"fig_why_{SET}")
print(f"imagination: {len(A)} decisions; picked candidate: imagined {di[ar, pick].mean():+.1f} px, true {dt[ar, pick].mean():+.1f} px "
      f"(json: {R['joint']['predicted_change_of_selected_px']:+.1f}, {R['joint']['true_change_of_selected_px']:+.1f}); "
      f"candidates whose block moves < 0.5 px: {np.mean(np.abs(dt) < 0.5):.3f}, of these imagined progress > 5 px: "
      f"{np.mean(di[np.abs(dt) < 0.5] < -5):.3f}, mean imagined change there {di[np.abs(dt) < 0.5].mean():+.1f} px")
