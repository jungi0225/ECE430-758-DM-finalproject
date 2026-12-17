"""Batched closed-loop rollouts with per-episode noise streams."""
import time
import numpy as np
import torch

from .common import episode_generator


def run_rollout(planner, pool, env_seeds, sseeds, want_traces=False):
    """Evaluate one method on len(env_seeds) episodes.  Returns (episodes, resources[, traces])."""
    dev = planner.device
    n = len(env_seeds)
    obs = pool.reset(env_seeds)
    gens = [episode_generator(e, s) for e, s in zip(env_seeds, sseeds)]
    state = planner.new_state(n)
    done = np.zeros(n, dtype=bool)
    plans = np.zeros(n, dtype=np.int64)
    nfe = np.zeros(n, dtype=np.int64)
    t_inf = t_env = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while not done.all():
        act = np.flatnonzero(~done)
        # warm-started planners need homogeneous batches: first decisions are planned separately
        groups = [act]
        if planner.m["warm"] is not None:
            first = plans[act] == 0
            groups = [g for g in (act[first], act[~first]) if len(g)]
        for g in groups:
            ob = torch.from_numpy(obs[g].astype(np.float32)).to(dev)
            a = time.perf_counter()
            actions, info = planner.plan(ob, [gens[i] for i in g], state, g, pool)
            torch.cuda.synchronize()
            b = time.perf_counter()
            o, r, d, _ = pool.step(g, actions)
            c = time.perf_counter()
            t_inf += b - a; t_env += c - b
            obs[g] = o; done[g] = d; plans[g] += 1; nfe[g] += info["nfe"]
    wall = time.perf_counter() - t0
    fin = pool.final()
    episodes = []
    for i in range(n):
        f = fin[i]
        episodes.append({"env_seed": int(env_seeds[i]), "sseed": int(sseeds[i]), "score": f["score"],
                         "steps": f["steps"], "plans": int(plans[i]), "nfe": int(nfe[i]),
                         "final_reward": f["final_reward"], "argmax_step": f["argmax_step"]})
    res = {"wall_seconds": wall, "inference_seconds": t_inf, "env_seconds": t_env, "episodes": n}
    traces = pool.traces() if want_traces else None
    pool.release()
    return episodes, res, traces
