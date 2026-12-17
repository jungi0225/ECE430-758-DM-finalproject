"""Wall-clock latency of ONE decision (batch of one observation) for several planners.

  python analysis/latency.py results/latency.json
Run on an otherwise idle GPU.
"""
import sys, json, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dpx import common
from dpx.common import load_policy, setup_torch, episode_generator
import numpy as np
import torch
from dpx.envpool import EnvPool
from dpx.planner import Planner

setup_torch()
out = pathlib.Path(sys.argv[1])
methods = json.loads(pathlib.Path(sys.argv[2]).read_text())
pool = EnvPool(n_workers=1)
obs_np = pool.reset([9600000]).astype(np.float32)
res = {}
for arch in ("cnn", "trf"):
    pol, _ = load_policy(arch, "train_0")
    obs = torch.from_numpy(obs_np).to("cuda:0")
    for tag, m in methods.items():
        if m.get("select") == "goal" and arch != "cnn":
            continue
        pl = Planner(pol, m, goal_kps=pool.goal_kps)
        st = pl.new_state(1)
        g = [episode_generator(9600000, 0)]
        ts = []
        for i in range(25):
            torch.cuda.synchronize(); a = time.perf_counter()
            pl.plan(obs, g, st, np.array([0]), pool)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - a)
        ts = np.array(ts[5:]) * 1e3
        res[f"{arch}/{tag}"] = {"ms_median": float(np.median(ts)), "ms_p90": float(np.percentile(ts, 90)),
                               "nfe": pl.nfe_per_plan, "sequential_steps": len(pl.ts), "K": pl.K}
        print(f"{arch}/{tag:24s} {np.median(ts):8.1f} ms  nfe={pl.nfe_per_plan}", flush=True)
pool.close()
res["_gpu"] = torch.cuda.get_device_name()
out.write_text(json.dumps(res, indent=1))
