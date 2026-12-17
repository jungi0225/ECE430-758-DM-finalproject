"""Evaluate one or more methods on one checkpoint.

  python run.py --arch trf --ckpt train_0 --states hold:0:200 --sseeds 100:102 \
      --methods methods/traces.json --out results/check

`--methods` is a JSON file  {"tag": {method dict}, ...}  (see dpx/planner.py DEFAULTS).
One result file per (arch, checkpoint, tag); finished files are reused if the spec matches.
"""
import argparse
import datetime
import json
import pathlib
import time

from dpx import common
from dpx.common import load_policy, setup_torch, state_seeds
import numpy as np
import torch
from dpx.envpool import EnvPool
from dpx.planner import Planner, DEFAULTS
from dpx.rollout import run_rollout


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=common.ARCHS)
    ap.add_argument("--ckpt", required=True, choices=common.CKPTS)
    ap.add_argument("--states", required=True, help="'test', 'dev:a:b' or 'hold:a:b'")
    ap.add_argument("--sseeds", required=True, help="a:b  -> sampling seeds a..b-1")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1200, help="max episodes per rollout batch")
    ap.add_argument("--traces", action="store_true")
    args = ap.parse_args()

    setup_torch()
    methods = json.loads(pathlib.Path(args.methods).read_text())
    if args.only:
        methods = {k: methods[k] for k in args.only.split(",")}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = (int(v) for v in args.sseeds.split(":"))
    sseeds = list(range(a, b))
    states = state_seeds(args.states, args.ckpt)
    env_seeds = [s for s in states for _ in sseeds]
    ep_sseeds = [q for _ in states for q in sseeds]

    policy = pool = None
    member_cache = {}
    for tag, method in methods.items():
        dest = out / f"{args.arch}_{args.ckpt}__{tag}.json"
        spec = {"arch": args.arch, "ckpt": args.ckpt, "states": args.states, "sseeds": args.sseeds,
                "method": {**DEFAULTS, **method}}
        if dest.exists():
            old = json.loads(dest.read_text())
            assert old["spec"] == spec, f"spec mismatch for cached {dest}"
            print(f"[cached] {dest.name} mean={old['mean_score']:.4f}", flush=True)
            continue
        if policy is None:
            policy, _ = load_policy(args.arch, args.ckpt)
            pool = EnvPool(n_workers=args.workers)
        members = None
        if method.get("ensemble"):
            for c in method["ensemble"]:
                if c not in member_cache:
                    member_cache[c] = policy if c == args.ckpt else load_policy(args.arch, c)[0]
            members = [member_cache[c] for c in method["ensemble"]]
        planner = Planner(policy, method, goal_kps=pool.goal_kps, members=members)
        started = utc()
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        episodes, res_all, tr_all = [], [], {}
        for c in range(0, len(env_seeds), args.batch):
            eps, res, tr = run_rollout(planner, pool, env_seeds[c:c + args.batch],
                                       ep_sseeds[c:c + args.batch], want_traces=args.traces)
            if tr is not None:
                for i, v in tr.items():
                    tr_all[c + i] = v
            episodes += eps
            res_all.append(res)
        scores = np.array([e["score"] for e in episodes])
        result = {
            "spec": spec, "tag": tag,
            "mean_score": float(scores.mean()),
            "success_rate": float((scores >= 1.0).mean()),
            "n_episodes": len(episodes),
            "mean_nfe_per_plan": planner.nfe_per_plan,
            "timesteps": planner.ts,
            "diag": planner.diag_summary(),
            "resources": {"start_utc": started, "end_utc": utc(), "seconds": time.perf_counter() - t0,
                          "inference_seconds": sum(r["inference_seconds"] for r in res_all),
                          "env_seconds": sum(r["env_seconds"] for r in res_all),
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "gpu": torch.cuda.get_device_name(), "cuda_visible_devices":
                          __import__("os").environ.get("CUDA_VISIBLE_DEVICES")},
            "episodes": episodes,
        }
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(dest)
        if args.traces:
            np.savez_compressed(out / f"{args.arch}_{args.ckpt}__{tag}__traces.npz",
                                **{f"t{i}": v["trace"] for i, v in tr_all.items()},
                                **{f"i{i}": np.array(v["init"]) for i, v in tr_all.items()})
        r = result["resources"]
        print(f"[done] {dest.name} mean={result['mean_score']:.4f} succ={result['success_rate']:.3f} "
              f"n={len(episodes)} nfe/plan={planner.nfe_per_plan} t={r['seconds']:.1f}s "
              f"(inf {r['inference_seconds']:.1f}s env {r['env_seconds']:.1f}s)", flush=True)
    if pool is not None:
        pool.close()


if __name__ == "__main__":
    main()
