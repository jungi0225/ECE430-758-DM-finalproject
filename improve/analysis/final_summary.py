"""Tables of the confirmatory evaluation.

  python analysis/final_summary.py            # reads results/final_test, results/final_hold
Writes analysis/out/final_summary.json and prints one table per (set, architecture).

Intervals: `ci`, `diff_ci` resample the initial states, jointly for the three checkpoints on the
held-out set (shared states) and per checkpoint on the official test set (own states).
`ci_protocol`, `diff_ci_protocol` are the independent per-checkpoint resampling written in
protocol_final.json; on the held-out set they are narrower because they ignore that a state's
difficulty is correlated across checkpoints.  The report uses the first kind.
"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from dpx.stats import load_dir, mean_ci, paired_diff

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
NB = 10000


def success_run(run):
    """Same structure as a run, but with a 0/1 success indicator as 'score'."""
    return {c: {k: {"score": float(e["score"] >= 1.0)} for k, e in eps.items()} for c, eps in run.items()}


def pooled_over_checkpoints(run):
    """{(state, sseed): mean score over checkpoints} for runs that share initial states."""
    keys = set.intersection(*[set(eps) for eps in run.values()])
    return {k: {"score": float(np.mean([eps[k]["score"] for eps in run.values()]))} for k in keys}


def summarize_set(name, path):
    data, meta = load_dir(path)
    out = {}
    for arch in ("cnn", "trf"):
        base = data.get((arch, "ddpm100"))
        rows = {}
        for (a, tag), run in sorted(data.items()):
            if a != arch:
                continue
            m, lo, hi = mean_ci(run, n_boot=NB)
            sm, slo, shi = mean_ci(success_run(run), n_boot=NB)
            eps = [e for c in run.values() for e in c.values()]
            row = dict(mean=m, ci=[lo, hi], ci_protocol=list(mean_ci(run, n_boot=NB, joint=False)[1:]),
                       success=sm, success_ci=[slo, shi], n=len(eps),
                       n_ckpt=len(run), nfe=meta[(a, tag, sorted(run)[0])]["mean_nfe_per_plan"],
                       steps=float(np.mean([e["steps"] for e in eps])),
                       plans=float(np.mean([e["plans"] for e in eps])),
                       catastrophic=float(np.mean([e["score"] < 0.05 for e in eps])))
            if base is not None and tag != "ddpm100":
                ref, ref_s = base, success_run(base)
                if len(run) == 1 and len(base) > 1:
                    # one policy built from all checkpoints, evaluated once on shared states:
                    # compare with the per-state average of the individual checkpoints' baselines
                    key = next(iter(run))
                    ref = {key: pooled_over_checkpoints(base)}
                    ref_s = {key: pooled_over_checkpoints(success_run(base))}
                d, dlo, dhi = paired_diff(run, ref, n_boot=NB)
                s, sl, sh = paired_diff(success_run(run), ref_s, n_boot=NB)
                row.update(diff=d, diff_ci=[dlo, dhi], success_diff=s, success_diff_ci=[sl, sh],
                           diff_ci_protocol=list(paired_diff(run, ref, n_boot=NB, joint=False)[1:]))
            rows[tag] = row
        out[arch] = rows
        print(f"\n===== {name} / {arch}")
        print(f"{'method':22s} {'NFE':>4s} {'score':>7s} {'95% CI':>17s} {'succ':>6s} {'cat':>6s} "
              f"{'d score vs DDPM-100':>30s} {'d succ':>24s}   n")
        for tag, r in rows.items():
            d = (f"{r['diff']:+.4f} [{r['diff_ci'][0]:+.4f},{r['diff_ci'][1]:+.4f}]" if "diff" in r else "")
            s = (f"{r['success_diff']:+.3f} [{r['success_diff_ci'][0]:+.3f},{r['success_diff_ci'][1]:+.3f}]"
                 if "diff" in r else "")
            print(f"{tag:22s} {r['nfe']:4d} {r['mean']:7.4f} [{r['ci'][0]:.4f},{r['ci'][1]:.4f}] "
                  f"{r['success']:6.3f} {r['catastrophic']:6.3f} {d:>30s} {s:>24s}   {r['n']}")
    return out


if __name__ == "__main__":
    summary = {}
    for name in ("test", "hold"):
        p = ROOT / "results" / f"final_{name}"
        if p.exists():
            summary[name] = summarize_set(name, p)
    (OUT / "final_summary.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", (OUT / "final_summary.json").relative_to(ROOT.parent))
