"""Explanatory figure (Korean labels): what happens inside ONE decision of the model-predictive
best-of-K planner, and how the same initial state ends for the baseline and for the planner.

  python analysis/explain_data.py cnn train_1 9600161 100 analysis/out/explain/cnn_train_1_9600161_100.pkl
  python analysis/explain_fig.py  analysis/out/explain/cnn_train_1_9600161_100.pkl 3 analysis/out/explain/explain_ko.png

Colours: three categorical slots that pass the all-pairs colour-vision checks (blue = pusher,
orange = selected candidate, aqua = goal); everything else is neutral, and every mark is labelled.
"""
import sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Polygon, Circle, FancyBboxPatch, Rectangle

FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"          # the only Hangul-capable outline font on this box
fm.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False})

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLOCK, MUTED = "#8c8c8c", "#666666"
GOAL = np.array([256.0, 256.0, np.pi / 4])
HZ = 10.0                                                       # control steps per second

src, dec_i, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D = pickle.load(open(src, "rb"))
tee = D["tee"]
ours, base = D["runs"]["mp_k8"], D["runs"]["ddpm100"]
dec = ours["decisions"][dec_i]


def outline(pose):
    """Outline of the T block (union of its two boxes) in world coordinates."""
    box = sorted(tee, key=lambda v: -np.ptp(v[:, 0]))           # bar first, stem second
    (bx0, by0), (bx1, by1) = box[0].min(0), box[0].max(0)
    (sx0, sy0), (sx1, sy1) = box[1].min(0), box[1].max(0)
    assert abs(sy0 - by1) < 1e-6
    v = np.array([(bx0, by0), (bx1, by0), (bx1, by1), (sx1, by1), (sx1, sy1), (sx0, sy1), (sx0, by1), (bx0, by1)])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return v @ np.array([[c, -s], [s, c]]).T + np.asarray(pose[:2])


def centre(pose):
    return outline(pose).mean(0)


def scene(ax, title, caption=None, view=None):
    c, h = (np.array([256.0, 256.0]), 256.0) if view is None else view
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] + h, c[1] - h); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS); sp.set_linewidth(1.0)
    ax.add_patch(Polygon(outline(GOAL), closed=True, fc=AQUA, ec="none", alpha=0.32, zorder=1))
    ax.set_title(title, fontsize=12.5, color=INK, loc="left", pad=22 if caption else 8, fontweight="bold")
    if caption:
        ax.text(0, 1.02, caption, transform=ax.transAxes, fontsize=9.6, color=INK2, va="bottom", ha="left")


def block(ax, pose, **kw):
    kw = {"fc": BLOCK, "ec": "none", "zorder": 2, **kw}
    ax.add_patch(Polygon(outline(pose), closed=True, **kw))


def ghost(ax, pose, color):
    ax.add_patch(Polygon(outline(pose), closed=True, fc="none", ec=color, lw=1.5, ls=(0, (4, 2.5)), zorder=4))


def pusher(ax, pos):
    ax.add_patch(Circle(pos, 15, fc=BLUE, ec=SURF, lw=1.6, zorder=8))


def path(ax, k, color, lw, alpha=1.0, z=5, arrow=False):
    p = np.vstack([dec["sims"][k]["start"][:2], dec["sims"][k]["path"][:, :2]])
    ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=lw, alpha=alpha, zorder=z, solid_capstyle="round", solid_joinstyle="round")
    if arrow:
        ax.annotate("", xy=p[-1], xytext=p[-2], zorder=z + 1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=13, shrinkA=0, shrinkB=0))
    return p


def note(ax, text, xy, frac, ha="left", va="center"):
    ax.annotate(text, xy=xy, xytext=frac, textcoords="axes fraction", fontsize=9.8, color=INK, ha=ha, va=va, zorder=20,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.18", fc=SURF, ec="none", alpha=0.85))


def corner(ax, text):
    ax.text(0.04, 0.045, text, transform=ax.transAxes, fontsize=9.8, color=INK, va="bottom", ha="left", zorder=20,
            bbox=dict(boxstyle="round,pad=0.18", fc=SURF, ec="none", alpha=0.85))


def nearest(poly, frac, view):
    """Vertex of `poly` closest to a label placed at axes fraction `frac`."""
    c, h = view
    q = np.array([c[0] - h + frac[0] * 2 * h, c[1] + h - frac[1] * 2 * h])
    return poly[np.argmin(np.linalg.norm(poly - q, axis=1))]


kd = np.array([s["kpdist"] for s in dec["sims"]])
order = np.argsort(kd)
sel, worst = dec["sel"], int(order[-1])
assert sel == int(order[0]), "selected candidate is not the one with the smallest predicted distance"
st = dec["sims"][0]["start"]                       # pusher (x, y), block (x, y, angle) reconstructed from the observation
t_dec = dec["t"] / HZ
now_kd = float(np.linalg.norm(dec["obs"][-1][:18].reshape(9, 2) - D["goal_kps"], axis=1).mean())

best_pose, worst_pose = dec["sims"][sel]["path"][-1, 2:5], dec["sims"][worst]["path"][-1, 2:5]
pts = np.vstack([outline(GOAL), outline(st[2:5]), st[None, :2], outline(best_pose), outline(worst_pose)]
                + [s["path"][:, :2] for s in dec["sims"]])
lo, hi = pts.min(0) - 26, pts.max(0) + 26
VIEW = ((lo + hi) / 2, float(max(hi - lo) / 2))

fig = plt.figure(figsize=(14.2, 8.6), dpi=140, facecolor=SURF)
W, H0, X0, GAP = 0.212, 0.335, 0.035, 0.0335
YA, YB = 0.535, 0.045
axA = [fig.add_axes([X0 + i * (W + GAP), YA, W, H0]) for i in range(4)]
axB = [fig.add_axes([X0 + i * (W + GAP), YB, W, H0]) for i in range(4)]
fig.text(X0, 0.965, "한 번의 결정에서 일어나는 일", fontsize=15, color=INK, fontweight="bold", va="center")
fig.text(X0 + 0.232, 0.965, "0.8초마다 반복 · 결정 한 번에 신경망 호출 80회 (기준선은 100회) · ①–③은 확대한 화면", fontsize=10.5, color=INK2, va="center")
fig.text(X0, 0.474, "같은 시작 상태에서의 결과", fontsize=15, color=INK, fontweight="bold", va="center")
fig.text(X0 + 0.208, 0.474, f"held-out 초기 상태 {D['env_seed']} · 같은 모델(CNN) · 같은 노이즈 seed · 파란 선은 손끝이 지나간 길", fontsize=10.5, color=INK2, va="center")

# ---------------------------------------------------------------- A1: observation
ax = axA[0]
scene(ax, "① 관측", f"시작 후 {t_dec:.1f}초 · 블록–목표 거리 {now_kd:.0f} px", VIEW)
block(ax, st[2:5]); pusher(ax, st[:2])
note(ax, "T 블록", outline(st[2:5])[[0, 1, 2, 7]].mean(0), (0.05, 0.90))
note(ax, "손끝 (pusher)", st[:2], (0.40, 0.955))
note(ax, "목표 위치", outline(GOAL)[[3, 4, 5, 6]].mean(0), (0.60, 0.10))

# ---------------------------------------------------------------- A2: candidates
ax = axA[1]
scene(ax, "② 후보 8개 생성", "같은 관측에서 노이즈만 바꿔 8개 (각 10스텝)", VIEW)
block(ax, st[2:5], alpha=0.45)
for k in range(len(kd)):
    path(ax, k, MUTED, 1.1, alpha=0.8)
pusher(ax, st[:2])
mid = np.array([dec["sims"][k]["path"][len(dec["sims"][k]["path"]) // 2, :2] for k in range(len(kd))])
note(ax, "후보 하나 = 앞으로 1.5초 동안\n손끝이 움직일 경로", mid[np.argmin(mid[:, 0])], (0.05, 0.88))

# ---------------------------------------------------------------- A3: look-ahead
ax = axA[2]
scene(ax, "③ 시뮬레이터로 미리 실행", "점선: 그 후보를 실행하면 1.5초 뒤 블록이 있을 곳", VIEW)
block(ax, st[2:5], alpha=0.45)
path(ax, worst, MUTED, 1.1, alpha=0.9)
path(ax, sel, ORANGE, 1.7, z=6, arrow=True)
ghost(ax, worst_pose, MUTED)
ghost(ax, best_pose, ORANGE)
pusher(ax, st[:2])
fb, fw = (0.52, 0.09), (0.05, 0.88)
note(ax, f"가장 좋은 후보\n예측 거리 {kd[sel]:.0f} px", nearest(outline(best_pose), fb, VIEW), fb)
note(ax, f"가장 나쁜 후보\n예측 거리 {kd[worst]:.0f} px", nearest(outline(worst_pose), fw, VIEW), fw)

# ---------------------------------------------------------------- A4: ranked bars
cell = axA[3].get_position(); axA[3].remove()
ax = fig.add_axes([cell.x0 + 0.038, cell.y0 + 0.052, cell.width - 0.052, cell.height - 0.062])
fig.text(cell.x0, cell.y1 + 0.0335, "④ 가장 가까운 후보를 실행", fontsize=12.5, color=INK, fontweight="bold", va="bottom")
fig.text(cell.x0, cell.y1 + 0.0068, "후보별 예측 거리 · 앞의 8개 행동(0.8초)만 실행", fontsize=9.6, color=INK2, va="bottom")
xmax = float(np.ceil(kd.max() / 20) * 20 + 20)
ax.set_xlim(0, xmax); ax.set_ylim(len(kd) - 0.45, -0.55)
for sp in ("top", "right", "bottom"):
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color(AXIS)
ax.set_xticks(np.arange(0, xmax + 1, 40)); ax.set_yticks(range(len(kd)))
ax.set_yticklabels([f"후보 {k + 1}" for k in order], fontsize=9.6, color=INK2)
ax.tick_params(axis="both", length=0, labelsize=9.6, labelcolor=INK2)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("예측된 블록–목표 거리 (px, 작을수록 좋음)", fontsize=9.8, color=INK2, labelpad=6)
fig.canvas.draw()
bb = ax.get_window_extent()
px_x, px_y = bb.width / xmax, bb.height / (len(kd) + 0.1)
thick = min(22.0, 0.56 * px_y) / px_y                           # bar thickness in data units (<= 22 px)
r = 4.0 / px_x                                                  # 4 px corner radius at the data end
for i, k in enumerate(order):
    col = ORANGE if k == sel else AXIS
    v = kd[k]
    ax.add_patch(FancyBboxPatch((0, i - thick / 2), v, thick, boxstyle=f"round,pad=0,rounding_size={r}",
                                mutation_aspect=px_x / px_y, fc=col, ec="none", zorder=3))
    ax.add_patch(Rectangle((0, i - thick / 2), min(v, 2 * r), thick, fc=col, ec="none", zorder=3))   # square at the baseline
    if k in (sel, worst):
        ax.text(v + 3, i, f"{v:.0f} px" + ("  ← 선택" if k == sel else ""), fontsize=9.8, color=INK, va="center", ha="left")

# ---------------------------------------------------------------- B: outcome on the same initial state
ini = np.array(ours["init"])
tb, to = base["trace"], ours["trace"]
ax = axB[0]
scene(ax, "시작 상태", "두 방법 모두 여기서 출발")
block(ax, ini[2:5]); pusher(ax, ini[:2])

ax = axB[1]
scene(ax, f"기준선 · {len(tb) / HZ:.0f}초 후", f"100스텝 계획 1개씩 실행 · 점수 {base['final']['score']:.2f}")
block(ax, tb[-1, 4:7])
ax.plot(np.r_[ini[0], tb[:, 2]], np.r_[ini[1], tb[:, 3]], "-", color=BLUE, lw=1.0, alpha=0.55, zorder=5)
pusher(ax, tb[-1, 2:4])
corner(ax, "블록을 조금 건드린 뒤\n안쪽 모서리에서 멈춤")

ax = axB[2]
scene(ax, f"제안 방법 · {t_dec:.1f}초", "위 ①–④의 순간")
corner(ax, "아직 블록을 밀기 전")
block(ax, st[2:5])
ax.plot(np.r_[ini[0], to[:dec["t"], 2]], np.r_[ini[1], to[:dec["t"], 3]], "-", color=BLUE, lw=1.0, alpha=0.55, zorder=5)
pusher(ax, st[:2])

ax = axB[3]
scene(ax, f"제안 방법 · {len(to) / HZ:.1f}초에 성공", f"10스텝 후보 8개 중 선택 · 점수 {ours['final']['score']:.2f}")
block(ax, to[-1, 4:7])
ax.plot(np.r_[ini[0], to[:, 2]], np.r_[ini[1], to[:, 3]], "-", color=BLUE, lw=1.0, alpha=0.55, zorder=5)
pusher(ax, to[-1, 2:4])
corner(ax, "블록이 목표와 95% 이상 겹침")

fig.savefig(out, dpi=140, facecolor=SURF)
print("wrote", out)
print(f"decision {dec_i}: t = {t_dec:.1f} s, distance now {now_kd:.1f} px, predicted {np.round(np.sort(kd), 1).tolist()}, selected candidate {sel + 1}")
print(f"baseline: score {base['final']['score']:.3f}, {len(tb)} steps; ours: score {ours['final']['score']:.3f}, {len(to)} steps, {len(ours['decisions'])} decisions")
