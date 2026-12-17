"""Can the CNN policy's own imagined observations rank candidate action chunks?

At every decision of a plain DDIM-10 rollout we draw K=8 candidates and compare, per candidate,
the mean keypoint distance to the goal after the executed chunk as predicted by
  joint : the observation channels of the jointly sampled trajectory (what `select=goal` uses)
  re1   : one re-imagination given the candidate actions (action inpainting)
  re4   : the mean of four re-imaginations
with the value obtained from the model simulator (which matches reality to <0.1 px on average).
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dpx import common
from dpx.common import load_policy, setup_torch, episode_generator
import numpy as np
import torch
from dpx.envpool import EnvPool
from dpx.planner import Planner

setup_torch()
out = pathlib.Path(sys.argv[1])
n_states = int(sys.argv[2]) if len(sys.argv) > 2 else 40
K = 8
SIM = {"src": "obs", "agent_vel": "fd", "block_vel": "fd"}
pool = EnvPool(n_workers=8)
goal = torch.as_tensor(pool.goal_kps, dtype=torch.float32, device="cuda:0")
seeds = list(range(common.DEV_START + 400, common.DEV_START + 400 + n_states))
report = {}
rows = []
for ckpt in common.CKPTS:
    pol, _ = load_policy("cnn", ckpt)
    planner = Planner(pol, dict(sampler="ddim", steps=10, spacing="trailing", K=K, select="first"), goal_kps=pool.goal_kps)
    gen = torch.Generator(device="cuda:0").manual_seed(1234)
    n = len(seeds)
    obs = pool.reset(seeds)
    gens = [episode_generator(s, 0) for s in seeds]
    state = planner.new_state(n)
    done = np.zeros(n, dtype=bool)
    un = pol.normalizer["obs"].unnormalize
    s, e = planner.start, planner.start + planner.n_exec

    def kpd(nobs_pred):                       # (..., 20) normalised obs -> mean keypoint distance to goal
        kps = un(nobs_pred)[..., :18]
        kps = kps.reshape(*kps.shape[:-1], 9, 2)
        return (kps - goal).norm(dim=-1).mean(-1)

    while not done.all():
        act = np.flatnonzero(~done)
        ob = torch.from_numpy(obs[act].astype(np.float32)).to("cuda:0")
        actions, info = planner.plan(ob, [gens[i] for i in act], state, act, pool)
        x = planner.last_x                                              # (B, K, T, D)
        cur = (ob[:, -1, :18].reshape(-1, 9, 2) - goal).norm(dim=-1).mean(-1)      # (B,)
        joint = kpd(x[:, :, e, 2:])                                     # (B, K)
        re = kpd(planner.reimagine(x, ob, M=4, steps=10, generator=gen)[:, :, :, e])   # (B, K, 4)
        cand = pol.normalizer["action"].unnormalize(x[..., :2])[:, :, s:e].cpu().numpy().astype(np.float64)
        true = torch.as_tensor(pool.lookahead(act, cand, SIM)[..., 2], device="cuda:0", dtype=torch.float32)
        rows.append(torch.stack([cur[:, None].expand(-1, K), true, joint, re[..., 0], re.mean(-1)], dim=-1).cpu().numpy())
        o, r, d, _ = pool.step(act, actions)
        obs[act] = o; done[act] = d
    pool.release()
pool.close()
A = np.concatenate(rows)                    # (decisions, K, 5): cur, true, joint, re1, re4
np.save(out.with_suffix(".npy"), A.astype(np.float32))
cur, true = A[..., 0], A[..., 1]
dtrue = true - cur                           # true change of goal distance (negative = progress)
spread = true.max(1) - true.min(1)
inf = spread > 2.0                           # decisions where the choice matters by more than 2 px
report["n_decisions"] = int(len(A)); report["frac_informative"] = float(inf.mean())
report["true_spread_px_mean_informative"] = float(spread[inf].mean())


def spearman(a, b):
    ra, rb = a.argsort(1).argsort(1).astype(float), b.argsort(1).argsort(1).astype(float)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1) + 1e-12)


for j, name in ((2, "joint"), (3, "re1"), (4, "re4")):
    pred = A[..., j]
    dpred = pred - cur
    sel = pred.argmin(1)
    ar = np.arange(len(A))
    regret = true[ar, sel] - true.min(1)
    report[name] = {
        "abs_err_px_mean": float(np.abs(pred - true).mean()),
        "abs_err_px_mean_when_true_move_gt2": float(np.abs(pred - true)[np.abs(dtrue) > 2].mean()),
        "corr_change_all": float(np.corrcoef(dpred.ravel(), dtrue.ravel())[0, 1]),
        "spearman_within_decision_informative": float(spearman(pred[inf], true[inf]).mean()),
        "top1_agreement_informative": float((sel[inf] == true[inf].argmin(1)).mean()),
        "regret_px_informative": float(regret[inf].mean()),
        "true_change_of_selected_px": float(dtrue[ar, sel].mean()),
        "predicted_change_of_selected_px": float(dpred[ar, sel].mean()),
    }
report["first_candidate"] = {"regret_px_informative": float((true[:, 0] - true.min(1))[inf].mean()),
                             "true_change_px": float(dtrue[:, 0].mean())}
report["oracle"] = {"true_change_of_selected_px": float((true.min(1) - cur[:, 0]).mean())}
print(json.dumps(report, indent=1))
out.write_text(json.dumps(report, indent=1))
