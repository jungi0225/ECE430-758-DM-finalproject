"""How long does it take to reach the goal?  Baseline (ddpm100) against the model-predictive planner.

Post-hoc analysis of the stored confirmatory episodes (not part of the frozen protocol):
  * fraction of episodes solved within T seconds of task time (control runs at 10 Hz),
  * time to success on the episodes that BOTH methods solve (same checkpoint, state and seed index),
    difference with a cluster bootstrap over initial states,
  * decisions per episode, and compute per episode = decisions x measured batch-1 latency.

  python analysis/time_to_success.py [method_tag]        -> analysis/out/time_to_success.json
"""
import json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CK = ("train_0", "train_1", "train_2")
HZ = 10.0
TAG = sys.argv[1] if len(sys.argv) > 1 else "mp_k8"
L = json.loads((HERE / "out" / "latency.json").read_text())


def load(split, arch, tag):
    out = {}
    for ck in CK:
        d = json.loads((ROOT / "results" / f"final_{split}" / f"{arch}_{ck}__{tag}.json").read_text())
        for e in d["episodes"]:
            out[(ck, e["env_seed"], e["sseed"])] = (e["score"], e["steps"], e["plans"])
    return out


def describe(d, keys, lat_ms):
    sc = np.array([d[k][0] for k in keys]); st = np.array([d[k][1] for k in keys]); pl = np.array([d[k][2] for k in keys])
    ok = sc >= 1 - 1e-9
    t = np.where(ok, st, np.inf) / HZ
    return {"episodes": len(keys), "success": float(ok.mean()),
            "solved_within_s": {str(T): float(np.mean(t <= T)) for T in (5, 10, 15, 20, 25, 30)},
            "time_to_success_s_mean": float(st[ok].mean() / HZ), "time_to_success_s_median": float(np.median(st[ok]) / HZ),
            "episode_length_s_mean_failures_as_30": float(st.mean() / HZ),
            "decisions_per_episode": float(pl.mean()), "latency_ms_per_decision": lat_ms,
            "compute_s_per_episode": float(pl.mean() * lat_ms / 1000)}


res = {"method": TAG, "note": "post-hoc; compute = decisions x batch-1 latency from analysis/out/latency.json"}
rng = np.random.default_rng(731)
for split in ("hold", "test"):
    for arch in ("cnn", "trf"):
        b, m = load(split, arch, "ddpm100"), load(split, arch, TAG)
        keys = sorted(set(b) & set(m))                     # test: the baseline has more sampling seeds
        r = {"baseline": describe(b, keys, L[f"{arch}/ddpm100"]["ms_median"]),
             "method": describe(m, keys, L[f"{arch}/{TAG}"]["ms_median"])}
        both = [k for k in keys if b[k][0] >= 1 - 1e-9 and m[k][0] >= 1 - 1e-9]
        tb = np.array([b[k][1] for k in both]) / HZ; tm = np.array([m[k][1] for k in both]) / HZ
        groups = {}
        for i, k in enumerate(both):                       # cluster: the state (held-out states are shared by the checkpoints)
            groups.setdefault(k[1] if split == "hold" else k[:2], []).append(i)
        groups = [np.array(g) for g in groups.values()]
        dd = tm - tb
        bs = np.array([dd[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean()
                       for _ in range(10000)])
        # the same episodes with the computation added (robot waits while the planner computes)
        lb, lm = L[f"{arch}/ddpm100"]["ms_median"] / 1000, L[f"{arch}/{TAG}"]["ms_median"] / 1000
        cb = np.array([b[k][2] for k in both]) * lb; cm = np.array([m[k][2] for k in both]) * lm
        r["both_succeed_with_compute"] = {"baseline_compute_s_mean": float(cb.mean()), "method_compute_s_mean": float(cm.mean()),
                                          "baseline_total_s_mean": float((tb + cb).mean()), "method_total_s_mean": float((tm + cm).mean())}
        r["both_succeed"] = {"n": len(both), "baseline_s_mean": float(tb.mean()), "method_s_mean": float(tm.mean()),
                             "baseline_s_median": float(np.median(tb)), "method_s_median": float(np.median(tm)),
                             "diff_s": float(dd.mean()), "diff_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             "method_faster_frac": float(np.mean(dd < 0))}
        res[f"{split}/{arch}"] = r
        s = r["both_succeed"]
        print(f"{split}/{arch}: solved within 10/20/30 s  baseline "
              + "/".join(f"{100 * r['baseline']['solved_within_s'][T]:.0f}%" for T in ("10", "20", "30"))
              + "  " + TAG + " " + "/".join(f"{100 * r['method']['solved_within_s'][T]:.0f}%" for T in ("10", "20", "30"))
              + f" | both succeed (n={s['n']}): {s['baseline_s_mean']:.1f}s vs {s['method_s_mean']:.1f}s, diff {s['diff_s']:+.2f}s "
              f"[{s['diff_ci'][0]:+.2f}, {s['diff_ci'][1]:+.2f}] | compute/episode {r['baseline']['compute_s_per_episode']:.1f}s vs "
              f"{r['method']['compute_s_per_episode']:.1f}s | both succeed, motion+compute: "
              f"{r['both_succeed_with_compute']['baseline_total_s_mean']:.1f}s vs {r['both_succeed_with_compute']['method_total_s_mean']:.1f}s "
              f"(compute {r['both_succeed_with_compute']['baseline_compute_s_mean']:.1f}s vs {r['both_succeed_with_compute']['method_compute_s_mean']:.1f}s)")
out = HERE / "out" / ("time_to_success.json" if TAG == "mp_k8" else f"time_to_success_{TAG}.json")
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
