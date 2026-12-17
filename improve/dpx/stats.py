"""Loading result files and paired statistics.

The sampling unit is the initial state (cluster): repeated sampling seeds of the same state are
averaged first, then states are resampled: within each checkpoint where checkpoints have their own
states (official test set), jointly for all checkpoints where they share them (held-out set).
"""
import json
import pathlib
import numpy as np


def load_dir(path, arch=None):
    """-> {(arch, tag): {ckpt: {(env_seed, sseed): episode}}} plus meta per (arch, tag, ckpt)."""
    data, meta = {}, {}
    paths = [path] if isinstance(path, (str, pathlib.Path)) else list(path)
    files = [f for q in paths for f in sorted(pathlib.Path(q).glob("*.json"))]
    for f in files:
        r = json.loads(f.read_text())
        a, c, tag = r["spec"]["arch"], r["spec"]["ckpt"], r["tag"]
        if arch and a != arch:
            continue
        data.setdefault((a, tag), {})[c] = {(e["env_seed"], e["sseed"]): e for e in r["episodes"]}
        meta[(a, tag, c)] = {k: r[k] for k in ("mean_score", "success_rate", "n_episodes",
                                               "mean_nfe_per_plan", "timesteps", "resources", "spec")}
    return data, meta


def state_means(run, key="score"):
    """run: {ckpt: {(env_seed, sseed): ep}} -> {ckpt: (sorted env_seeds, mean over sseeds)}"""
    out = {}
    for c, eps in run.items():
        by = {}
        for (es, ss), e in eps.items():
            by.setdefault(es, []).append(e[key])
        seeds = sorted(by)
        out[c] = (seeds, np.array([np.mean(by[s]) for s in seeds]))
    return out


def _shared(state_lists):
    """True if several checkpoints were evaluated on one and the same list of initial states."""
    return len(state_lists) > 1 and all(list(s) == list(state_lists[0]) for s in state_lists)


def mean_ci(run, key="score", n_boot=10000, seed=731, joint=None):
    """Mean over checkpoints (equal weight) with a cluster-bootstrap 95% CI over initial states.

    joint=False: states are resampled independently within each checkpoint (stratified bootstrap,
                 as written in protocol_final.json).
    joint=True : every checkpoint uses the same resampled states.  This is the right unit when the
                 checkpoints share their states (held-out and development sets): the difficulty of a
                 state is correlated across checkpoints, which independent resampling ignores.
    joint=None : joint if the checkpoints share their states, independent otherwise (official test
                 states differ per checkpoint).
    """
    sm = state_means(run, key)
    rng = np.random.default_rng(seed)
    point = float(np.mean([v.mean() for _, v in sm.values()]))
    if joint is None:
        joint = _shared([s for s, _ in sm.values()])
    if joint:
        assert _shared([s for s, _ in sm.values()]), "joint resampling needs shared states"
        v = np.mean([v for _, v in sm.values()], axis=0)          # per-state mean over checkpoints
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        boots = v[idx].mean(1)
    else:
        boots = np.zeros(n_boot)
        for _, v in sm.values():
            idx = rng.integers(0, len(v), size=(n_boot, len(v)))
            boots += v[idx].mean(1)
        boots /= len(sm)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_diff(run_a, run_b, key="score", n_boot=10000, seed=731, joint=None):
    """mean(a) - mean(b) on common (ckpt, state); cluster-bootstrap CI over states (`joint`: see mean_ci)."""
    sa, sb = state_means(run_a, key), state_means(run_b, key)
    rng = np.random.default_rng(seed)
    commons, diffs = [], []
    for c in sa:
        if c not in sb:
            continue
        da = dict(zip(*sa[c])); db = dict(zip(*sb[c]))
        common = sorted(set(da) & set(db))
        commons.append(common)
        diffs.append(np.array([da[s] - db[s] for s in common]))
    point = float(np.mean([d.mean() for d in diffs]))
    if joint is None:
        joint = _shared(commons)
    if joint:
        assert _shared(commons), "joint resampling needs shared states"
        d = np.mean(diffs, axis=0)                                # per-state difference, mean over checkpoints
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(1)
    else:
        boots = np.zeros(n_boot)
        for d in diffs:
            idx = rng.integers(0, len(d), size=(n_boot, len(d)))
            boots += d[idx].mean(1)
        boots /= len(diffs)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def summarize(path, baseline="ddpm100", arch=None, key="score", n_boot=4000):
    data, meta = load_dir(path, arch)
    rows = []
    for (a, tag), run in sorted(data.items()):
        m, lo, hi = mean_ci(run, key, n_boot)
        per = {c: float(np.mean([e[key] for e in eps.values()])) for c, eps in sorted(run.items())}
        succ = float(np.mean([e["score"] >= 1.0 for eps in run.values() for e in eps.values()]))
        steps = float(np.mean([e["steps"] for eps in run.values() for e in eps.values()]))
        nfe = meta[(a, tag, sorted(run)[0])]["mean_nfe_per_plan"]
        row = dict(arch=a, tag=tag, mean=m, lo=lo, hi=hi, per=per, succ=succ, steps=steps, nfe=nfe,
                   n=sum(len(e) for e in run.values()))
        if (a, baseline) in data and tag != baseline:
            row["diff"], row["dlo"], row["dhi"] = paired_diff(run, data[(a, baseline)], key, n_boot)
        rows.append(row)
    return rows


def print_table(rows):
    print(f"{'arch':4s} {'tag':34s} {'nfe':>5s} {'mean':>7s} {'95% CI':>17s} {'succ':>6s} {'steps':>6s} "
          f"{'diff vs base':>12s} {'95% CI':>19s}  per-ckpt")
    for r in rows:
        d = (f"{r['diff']:+12.4f} [{r['dlo']:+.4f},{r['dhi']:+.4f}]" if "diff" in r else " " * 32)
        per = " ".join(f"{v:.3f}" for v in r["per"].values())
        print(f"{r['arch']:4s} {r['tag']:34s} {r['nfe']:5d} {r['mean']:7.4f} [{r['lo']:.4f},{r['hi']:.4f}] "
              f"{r['succ']:6.3f} {r['steps']:6.1f} {d}  {per}  n={r['n']}")


if __name__ == "__main__":
    import sys
    rows = summarize(sys.argv[1].split(","), baseline=sys.argv[2] if len(sys.argv) > 2 else "ddpm100",
                     arch=sys.argv[3] if len(sys.argv) > 3 else None)
    print_table(rows)
