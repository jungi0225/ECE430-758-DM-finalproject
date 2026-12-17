"""Figure 2 of the report: one decision of the model-predictive best-of-K planner.

  python analysis/fig_method.py [episode.pkl] [decision]      -> paper/figs/fig_method.pdf

The episode file is written by analysis/explain_data.py (needs the GPU, ~1 min):
  python analysis/explain_data.py cnn train_1 9600161 100 analysis/out/explain/cnn_train_1_9600161_100.pkl
"""
import sys, pickle
import numpy as np
from matplotlib.patches import Polygon, Circle
import matplotlib.pyplot as plt
from paper_style import HERE, INK, INK2, GRID, AXIS, SURF, BLUE, AQUA, MUTED, TEXT_WIDTH, clean, save

src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "out" / "explain" / "cnn_train_1_9600161_100.pkl")
dec_i = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D = pickle.load(open(src, "rb"))
tee = D["tee"]
run = D["runs"]["mp_k8"]
dec = run["decisions"][dec_i]
GOAL = np.array([256.0, 256.0, np.pi / 4])
HZ = 10.0
BLOCK = "#9a9a9a"


def outline(pose):
    """Outline of the T block (union of its two boxes) in world coordinates."""
    box = sorted(tee, key=lambda v: -np.ptp(v[:, 0]))           # bar first, stem second
    (bx0, by0), (bx1, by1) = box[0].min(0), box[0].max(0)
    (sx0, sy0), (sx1, sy1) = box[1].min(0), box[1].max(0)
    assert abs(sy0 - by1) < 1e-6
    v = np.array([(bx0, by0), (bx1, by0), (bx1, by1), (sx1, by1), (sx1, sy1), (sx0, sy1), (sx0, by1), (bx0, by1)])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return v @ np.array([[c, -s], [s, c]]).T + np.asarray(pose[:2])


kd = np.array([s["kpdist"] for s in dec["sims"]])
order = np.argsort(kd)
sel, worst = dec["sel"], int(order[-1])
assert sel == int(order[0]), "selected candidate is not the one with the smallest predicted distance"
st = dec["sims"][0]["start"]                    # pusher (x, y), block (x, y, angle) reconstructed from the observation
now_kd = float(np.linalg.norm(dec["obs"][-1][:18].reshape(9, 2) - D["goal_kps"], axis=1).mean())
best_pose, worst_pose = dec["sims"][sel]["path"][-1, 2:5], dec["sims"][worst]["path"][-1, 2:5]
n_look = len(dec["sims"][sel]["path"])
pts = np.vstack([outline(GOAL), outline(st[2:5]), st[None, :2], outline(best_pose), outline(worst_pose)]
                + [s["path"][:, :2] for s in dec["sims"]])
lo, hi = pts.min(0) - 22, pts.max(0) + 22
C, Hh = (lo + hi) / 2, float(max(hi - lo) / 2)


def scene(ax):
    ax.set_xlim(C[0] - Hh, C[0] + Hh); ax.set_ylim(C[1] + Hh, C[1] - Hh); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS); sp.set_linewidth(0.6)
    ax.add_patch(Polygon(outline(GOAL), closed=True, fc=AQUA, ec="none", alpha=0.30, zorder=1))


def block(ax, pose, alpha=1.0):
    ax.add_patch(Polygon(outline(pose), closed=True, fc=BLOCK, ec="none", alpha=alpha, zorder=2))


def ghost(ax, pose, color, lw=1.0):
    ax.add_patch(Polygon(outline(pose), closed=True, fc="none", ec=color, lw=lw, ls=(0, (3.2, 2.0)), zorder=4))


def pusher(ax, pos):
    ax.add_patch(Circle(pos, 15, fc=INK, ec=SURF, lw=0.8, zorder=8))


def path(ax, k, color, lw, alpha=1.0, z=5, arrow=False):
    p = np.vstack([dec["sims"][k]["start"][:2], dec["sims"][k]["path"][:, :2]])
    ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=lw, alpha=alpha, zorder=z)
    if arrow:
        ax.annotate("", xy=p[-1], xytext=p[-3], zorder=z + 1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7, shrinkA=0, shrinkB=0))


def tag(ax, text, frac, xy=None, ha="left", va="center"):
    """Ink-coloured label at an axes fraction, optionally with a hairline leader to a data point."""
    kw = dict(fontsize=6.4, color=INK, ha=ha, va=va, zorder=20,
              bbox=dict(boxstyle="round,pad=0.12", fc=SURF, ec="none", alpha=0.82))
    if xy is None:
        ax.text(*frac, text, transform=ax.transAxes, **kw)
    else:
        ax.annotate(text, xy=xy, xytext=frac, textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1.5, shrinkB=1.5), **kw)


def title(fig, ax, letter, text):
    b = ax.get_position()
    fig.text(b.x0, b.y1 + 0.028, f"({letter})", fontsize=7.6, fontweight="bold", color=INK, va="bottom", ha="left")
    fig.text(b.x0 + 0.031, b.y1 + 0.028, text, fontsize=7.6, color=INK, va="bottom", ha="left")


W, Hfig = TEXT_WIDTH, 1.25
S = 1.06                                              # side of a scene panel (inches)
fig = plt.figure(figsize=(W, Hfig))
y0 = 0.03 / Hfig
axA = fig.add_axes([0.02 / W, y0, S / W, S / Hfig])
axB = fig.add_axes([1.27 / W, y0, S / W, S / Hfig])
axC = fig.add_axes([2.60 / W, 0.345 / Hfig, 2.76 / W, (0.03 + S - 0.345) / Hfig])   # same top edge as the scene panels

# (a) candidates
scene(axA)
block(axA, st[2:5], alpha=0.85)
for k in range(len(kd)):
    path(axA, k, MUTED, 0.7, alpha=0.95)
pusher(axA, st[:2])
tag(axA, "T block", (0.04, 0.93), outline(st[2:5])[[0, 1, 2, 7]].mean(0))
tag(axA, "pusher", (0.47, 0.93), st[:2] + np.array([6.0, -12.0]))
tag(axA, "goal", (0.74, 0.06), outline(GOAL)[[3, 4, 5, 6]].mean(0))
title(fig, axA, "a", "K = 8 candidates")

# (b) look-ahead
scene(axB)
block(axB, st[2:5], alpha=0.40)
path(axB, worst, MUTED, 0.7, alpha=0.95)
path(axB, sel, BLUE, 1.3, z=6, arrow=True)
ghost(axB, worst_pose, MUTED)
ghost(axB, best_pose, BLUE, lw=1.2)
pusher(axB, st[:2])
vb = outline(best_pose); vw = outline(worst_pose)
tag(axB, f"best: {kd[sel]:.0f} px", (0.50, 0.07), vb[np.argmax(vb[:, 1])])
tag(axB, f"worst: {kd[worst]:.0f} px", (0.04, 0.93), vw[np.argmin(vw[:, 1] + vw[:, 0])])
title(fig, axB, "b", "model look-ahead")

# (c) ranked bars
ax = axC
xmax = 200.0
ax.set_xlim(0, xmax); ax.set_ylim(len(kd) - 0.4, -0.6)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.set_yticks([]); ax.set_xticks(np.arange(0, xmax + 1, 50))
ax.grid(axis="x")
ax.set_xlabel(f"mean keypoint distance to the goal after {n_look / HZ:.1f} s (px)", labelpad=2.5)
thick = 0.58
for i, k in enumerate(order):
    v = kd[k]
    ax.barh(i, v, height=thick, color=BLUE if k == sel else AXIS, edgecolor="none", zorder=3)
    if k == sel:
        ax.text(v + 4, i, f"{v:.0f} px: executed", fontsize=6.4, color=INK, va="center", ha="left", zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc=SURF, ec="none"))
    elif k == worst:
        ax.text(v + 4, i, f"{v:.0f} px", fontsize=6.4, color=INK, va="center", ha="left")
ax.plot([now_kd, now_kd], [-0.6, len(kd) - 0.4], "-", color=INK2, lw=0.7, zorder=2)
ax.text(now_kd - 3, 3.5, f"now: {now_kd:.0f} px", fontsize=6.4, color=INK, va="center", ha="right")
title(fig, ax, "c", "predicted outcome of each candidate")

save(fig, "fig_method")
print(f"decision {dec_i}: t = {dec['t'] / HZ:.1f} s, look-ahead {n_look} actions, distance now {now_kd:.1f} px, "
      f"predicted {np.round(np.sort(kd), 1).tolist()}, episode score {run['final']['score']:.3f} in {run['final']['steps']} steps "
      f"(state {D['env_seed']}, {D['arch']} {D['ckpt']}, sampling seed {D['sseed']})")
