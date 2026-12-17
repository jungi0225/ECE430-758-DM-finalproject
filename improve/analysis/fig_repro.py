"""Reproduction figure of the report: logged score of each released checkpoint vs our re-evaluations.

  python analysis/fig_repro.py      -> paper/figs/fig_repro.pdf

One dot = the mean score over the checkpoint's 50 test states for one sampling seed (20 seeds,
results/final_test/*__ddpm100.json).  Diamond = the score logged for the same weights during
training (analysis/out/repro.json, taken from the public logs.json.txt of each run).

The figure stands next to Table 1 (paper/main.tex) and is drawn at its size on the page.  W_PT is
the width of its column.  H_PT makes the figure with its two-line caption as tall as the table with
its caption, so that both blocks start and end at the same height: the table block is 104.6 pt tall
and the last line of the figure caption sits 25.5 pt below the figure.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper_style import HERE, ROOT, INK, INK2, SURF, COL, TEXT_WIDTH, clean, save

R = json.loads((HERE / "out" / "repro.json").read_text())
rows = []
for arch, name in (("cnn", "CNN"), ("trf", "Transf.")):
    for i, pc in enumerate(R[arch]["per_ckpt"]):
        d = json.loads((ROOT / "results" / "final_test" / f"{arch}_{pc['ckpt']}__ddpm100.json").read_text())
        by = {}
        for e in d["episodes"]:
            by.setdefault(e["sseed"], []).append(e["score"])
        seeds = np.array([np.mean(v) for _, v in sorted(by.items())])
        assert len(seeds) == 20 and all(len(v) == 50 for v in by.values())
        rows.append((arch, f"{name} {i}", seeds, pc["logged_at_epoch"]))

W_PT, H_PT = 0.385 * TEXT_WIDTH * 72, 79.0          # size on the page (pt)
LEFT, RIGHT, TOP, BOTTOM = 35.8, 3.0, 11.0, 19.8    # margins around the plot area (pt)
KEY_X, KEY_Y = -0.2, 1.0                            # top left corner of the key (pt from the top left corner)
fig = plt.figure(figsize=(W_PT / 72, H_PT / 72))
ax = fig.add_axes([LEFT / W_PT, BOTTOM / H_PT, (W_PT - LEFT - RIGHT) / W_PT, (H_PT - TOP - BOTTOM) / H_PT])
clean(ax, grid="x")
ax.spines["left"].set_visible(False)
rng = np.random.default_rng(0)
for y, (arch, label, seeds, logged) in enumerate(rows):
    yy = y + (y >= 3) * 0.45
    jit = rng.uniform(-0.2, 0.2, size=len(seeds))
    ax.plot(seeds, yy + jit, "o", color=COL[arch], ms=2.5, mec=SURF, mew=0.3, alpha=0.9, zorder=3)
    ax.plot([logged], [yy], "D", color=INK, ms=3.4, mec=SURF, mew=0.5, zorder=4)
    ax.text(0.853, yy, label, fontsize=6.4, color=INK, va="center", ha="right")
ax.set_ylim(5.95, -0.55); ax.set_yticks([])
ax.set_xlim(0.858, 0.975); ax.set_xticks([0.86, 0.90, 0.94])
ax.tick_params(axis="x", pad=2.5)
ax.set_xlabel("mean score on the 50 test states", labelpad=2)
# one-line key in the top left corner, level with the first caption line of Table 1
fig.legend(handles=[Line2D([], [], color=INK2, lw=0, marker="o", ms=2.6, mew=0, label="one sampling seed"),
                    Line2D([], [], color=INK, lw=0, marker="D", ms=3.0, mew=0, label="logged during training")],
           loc="upper left", bbox_to_anchor=(KEY_X / W_PT, 1 - KEY_Y / H_PT), ncol=2, columnspacing=1.3,
           handlelength=0.6, handletextpad=0.25, borderpad=0.0, borderaxespad=0.0, fontsize=6.2)
# nothing may touch the edge of the figure (it would be cut off): measure the drawn area on a fine raster
fig.set_dpi(600)
fig.canvas.draw()
ink = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].min(axis=2) < 250
ys, xs = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
px = 72 / 600
margin = dict(left=xs[0] * px, right=(ink.shape[1] - 1 - xs[-1]) * px, top=ys[0] * px, bottom=(ink.shape[0] - 1 - ys[-1]) * px)
print("blank margin inside the figure (pt): " + ", ".join(f"{k} {v:.1f}" for k, v in margin.items()))
assert min(margin.values()) > 0.2, "something touches the edge of the figure"
save(fig, "fig_repro")
for arch, label, seeds, logged in rows:
    print(f"{label:10s} seeds {seeds.min():.3f}-{seeds.max():.3f} mean {seeds.mean():.4f}  logged {logged:.4f}  "
          f"seeds >= logged: {(seeds >= logged).sum()}/20")
