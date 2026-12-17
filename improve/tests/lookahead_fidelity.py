"""How well does the model simulator predict the real outcome of the chunk that is executed?

For each way of initialising the model simulator, roll out the CNN policy (K=4, look-ahead
selection) and compare the predicted mean keypoint distance to the goal after the chunk with the
distance actually observed after executing it.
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
pol, _ = load_policy("cnn", "train_0")
pool = EnvPool(n_workers=6)
goal = pool.goal_kps
seeds = list(range(common.DEV_START + 300, common.DEV_START + 360))
report = {}
VARIANTS = {
    "state_clone": {"src": "state"},
    "obs_track": {"src": "obs", "agent_vel": "track", "block_vel": "fd"},
    "obs_fd": {"src": "obs", "agent_vel": "fd", "block_vel": "fd"},
    "obs_zero_blockvel": {"src": "obs", "agent_vel": "track", "block_vel": "zero"},
}
for name, opt in VARIANTS.items():
    planner = Planner(pol, dict(sampler="ddim", steps=10, spacing="trailing", K=4, select="sim",
                                sim_metric="kpdist", sim_opt=opt), goal_kps=goal)
    n = len(seeds)
    obs = pool.reset(seeds)
    gens = [episode_generator(s, 0) for s in seeds]
    state = planner.new_state(n)
    done = np.zeros(n, dtype=bool)
    errs, moves = [], []
    # wrap pool.lookahead to capture predictions
    captured = {}
    orig = pool.lookahead

    def spy(idxs, cands, o=None):
        r = orig(idxs, cands, o)
        captured["res"], captured["idxs"] = r, np.array(idxs)
        return r
    pool.lookahead = spy
    while not done.all():
        act = np.flatnonzero(~done)
        ob = torch.from_numpy(obs[act].astype(np.float32)).to(planner.device)
        actions, info = planner.plan(ob, [gens[i] for i in act], state, act, pool)
        pred = captured["res"][..., 2].min(-1)            # kpdist of the selected candidate (argmin)
        before = np.linalg.norm(obs[act][:, -1, :18].reshape(-1, 9, 2) - goal, axis=-1).mean(-1)
        o, r, d, nst = pool.step(act, actions)
        after = np.linalg.norm(o[:, -1, :18].reshape(-1, 9, 2) - goal, axis=-1).mean(-1)
        full = (nst % 8 == 0) & ~d                         # chunk executed completely, episode still running
        errs.append(np.abs(pred - after)[full]); moves.append(np.abs(after - before)[full])
        obs[act] = o; done[act] = d
    pool.lookahead = orig
    fin = pool.final(); pool.release()
    e, mv = np.concatenate(errs), np.concatenate(moves)
    report[name] = {"n": int(len(e)), "abs_err_px_mean": float(e.mean()), "median": float(np.median(e)),
                    "p90": float(np.percentile(e, 90)), "p99": float(np.percentile(e, 99)),
                    "frac_err_gt_1px": float((e > 1).mean()),
                    "mean_actual_change_px": float(mv.mean()),
                    "score": float(np.mean([fin[i]["score"] for i in range(n)]))}
    print(name, json.dumps(report[name]), flush=True)
pool.close()
(common.IMPROVE / "tests" / "lookahead_fidelity.json").write_text(json.dumps(report, indent=1))
