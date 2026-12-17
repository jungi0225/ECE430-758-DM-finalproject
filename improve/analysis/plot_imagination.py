"""Imagined vs true progress of candidate chunks (CNN policy).  Input: results/diag/imagination.npy"""
import sys, pathlib, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = pathlib.Path(sys.argv[1]); out = sys.argv[2]
A = np.load(src)                      # (decisions, K, 5): cur, true, joint, re1, re4
cur, true, joint = A[..., 0], A[..., 1], A[..., 2]
dt, dj = true - cur, joint - cur      # change of mean keypoint distance to goal (negative = progress)
rng = np.random.default_rng(0)
sel = joint.argmin(1); ar = np.arange(len(A))
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.4))
idx = rng.choice(dt.size, size=min(6000, dt.size), replace=False)
ax[0].scatter(dt.ravel()[idx], dj.ravel()[idx], s=3, alpha=0.25, color="0.45", label="all candidates")
ax[0].scatter(dt[ar, sel], dj[ar, sel], s=4, alpha=0.5, color="#d62728", label="picked by imagination")
lim = [-60, 40]
ax[0].plot(lim, lim, "k--", lw=0.8)
ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("true change of goal distance (px)"); ax[0].set_ylabel("imagined change (px)")
ax[0].legend(fontsize=7, loc="upper left", markerscale=3)
ax[0].set_title("imagination is optimistic for what it picks", fontsize=9)
vals = [dt[:, 0].mean(), dt[ar, sel].mean(), dt.min(1).mean()]
pred = [dj[:, 0].mean(), dj[ar, sel].mean(), np.nan]
x = np.arange(3)
ax[1].bar(x - 0.18, vals, 0.36, color="#1f77b4", label="true")
ax[1].bar(x[:2] + 0.18, pred[:2], 0.36, color="#ff7f0e", label="imagined")
ax[1].set_xticks(x); ax[1].set_xticklabels(["first\ncandidate", "picked by\nimagination", "picked by\nsimulator"], fontsize=8)
ax[1].set_ylabel("mean change of goal distance per chunk (px)")
ax[1].axhline(0, color="k", lw=0.6); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out, dpi=170)
print("saved", out, "| true:", np.round(vals, 2), "imagined:", np.round(pred[:2], 2))
