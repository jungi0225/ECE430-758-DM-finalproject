"""Record every decision of ONE episode for the explanatory figure: all candidates, the model
simulator's verdict on each, the selected one, and the true trajectory -- for the baseline and
for the model-predictive best-of-K planner on the same initial state and sampling seed.

  python analysis/explain_data.py cnn train_1 9600002 100 analysis/out/explain/cnn_train_1_9600002_100.pkl
"""
import sys, json, pathlib, pickle, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dpx import common
from dpx.common import load_policy, setup_torch, episode_generator
import numpy as np
import torch
from dpx.envpool import EnvPool, _make_scratch, _sim_from_obs
from dpx.planner import Planner

arch, ckpt, seed, sseed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
out = pathlib.Path(sys.argv[5])
out.parent.mkdir(parents=True, exist_ok=True)
setup_torch()
M = json.loads((common.IMPROVE / "methods" / "final_mp.json").read_text())
methods = {"ddpm100": {}, "mp_k8": M["mp_k8"]}
OPT = {"src": "obs", "agent_vel": "fd", "block_vel": "fd"}

pool = EnvPool(n_workers=1)
pol, _ = load_policy(arch, ckpt)
local_kps = np.asarray(pool.kp_kwargs["local_keypoint_map"]["block"], dtype=np.float64)
scratch = _make_scratch(pool.kp_kwargs, OPT)
tee = [np.array([list(v) for v in sh.get_vertices()]) for sh in scratch.block.shapes]   # block polygons, body frame
res = {"arch": arch, "ckpt": ckpt, "env_seed": seed, "sseed": sseed, "goal_kps": pool.goal_kps,
       "local_kps": local_kps, "tee": tee, "runs": {}}
idx = np.array([0])
for tag, m in methods.items():
    pl = Planner(pol, m, goal_kps=pool.goal_kps)
    obs = pool.reset([seed])
    gens = [episode_generator(seed, sseed)]
    st = pl.new_state(1)
    done, decisions = False, []
    while not done:
        ob = torch.from_numpy(obs.astype(np.float32)).to(pl.device)
        actions, info = pl.plan(ob, gens, st, idx, pool)
        cand = pol.normalizer["action"].unnormalize(pl.last_x[..., :pl.Da])[0].cpu().numpy().astype(np.float64)  # (K, T, 2)
        look = cand[:, pl.start:]                                  # what the look-ahead simulates
        a0 = np.asarray(actions[0], dtype=np.float64)
        sel = int(np.argmin([np.abs(cand[k, pl.start:pl.start + len(a0)] - a0).max() for k in range(len(cand))]))
        shim = types.SimpleNamespace(obs=[obs[0, 0], obs[0, 1]])   # the two frames the policy sees
        sims = []
        for k in range(len(cand)):
            _sim_from_obs(shim, scratch, local_kps, OPT, None)
            start_pose = [*scratch.agent.position, *scratch.block.position, scratch.block.angle]
            path = []
            for a in look[k]:
                o, r, d, inf = scratch.step(a)
                path.append([*inf["pos_agent"], *inf["block_pose"], r])
                if d:
                    break
            kd = float(np.linalg.norm(scratch._get_obs()[:18].reshape(9, 2) - pool.goal_kps, axis=1).mean())
            sims.append({"start": np.array(start_pose, dtype=np.float64), "path": np.array(path), "kpdist": kd})
        la = pool.lookahead(idx, look[None], OPT)[0] if pl.K > 1 else None
        if la is not None:
            assert np.allclose(la[:, 2], [s["kpdist"] for s in sims], atol=1e-6), "figure simulation != planner look-ahead"
        decisions.append({"obs": obs[0].copy(), "cand": cand, "sel": sel, "sims": sims, "lookahead": la,
                          "t": int(sum(len(np.asarray(x["exec"])) for x in decisions)), "exec": a0})
        obs, r, d, _ = pool.step(idx, actions)
        done = bool(d[0])
    fin = pool.final()[0]
    tr = pool.traces()[0]
    pool.release()
    res["runs"][tag] = {"method": m, "start": pl.start, "n_exec": pl.n_exec, "decisions": decisions, "final": fin,
                        "init": tr["init"], "trace": tr["trace"]}
    print(f"{arch}/{ckpt} seed {seed} sseed {sseed} {tag:8s} score {fin['score']:.4f} steps {fin['steps']} decisions {len(decisions)}", flush=True)
pool.close()
pickle.dump(res, open(out, "wb"))
print("wrote", out)
