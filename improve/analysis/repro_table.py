"""Reproduction table: paper vs public training logs vs our multi-seed re-evaluation.

  python analysis/repro_table.py results/final_test out.json
"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from dpx.stats import load_dir, mean_ci
from dpx.common import ROOT

res_dir, out = sys.argv[1], pathlib.Path(sys.argv[2])
data, meta = load_dir(res_dir)
PAPER = {"cnn": (0.95, 0.91), "trf": (0.95, 0.79)}
LOGS = {"cnn": ROOT / "sources", "trf": ROOT / "transformer" / "sources"}
CK = {"cnn": ROOT / "checkpoints", "trf": ROOT / "transformer" / "checkpoints"}
report = {}
for arch in ("cnn", "trf"):
    run = data[(arch, "ddpm100")]
    rows = []
    for i, c in enumerate(sorted(run)):
        eps = run[c]
        sseeds = sorted({k[1] for k in eps})
        per_seed = np.array([np.mean([e["score"] for (es, ss), e in eps.items() if ss == s]) for s in sseeds])
        succ = float(np.mean([e["score"] >= 1 for e in eps.values()]))
        # public training log of this run
        log = [json.loads(l) for l in open(LOGS[arch] / c / "logs.json.txt") if l.strip()]
        ev = np.array([(r["epoch"], r["test/mean_score"]) for r in log if "test/mean_score" in r])
        ck = next((CK[arch] / c).glob("epoch=*.ckpt")).name
        epoch = int(ck.split("=")[1].split("-")[0])
        logged = float(ev[ev[:, 0] == epoch, 1][0])
        paper_window = ev[ev[:, 0] <= 4450]
        # the ten logged evaluations next to the released epoch (five before, five after): the same run at
        # almost the same stage of training, but not selected for a high score
        j = int(np.flatnonzero(ev[:, 0] == epoch)[0])
        near = np.r_[ev[max(0, j - 5):j, 1], ev[j + 1:j + 6, 1]]
        assert len(near) == 10
        rows.append(dict(ckpt=c, epoch=epoch, logged_at_epoch=logged,
                         logged_neighbours_mean=float(near.mean()),
                         rank_of_released_in_log=int((paper_window[:, 1] > logged).sum()) + 1,
                         log_max=float(paper_window[:, 1].max()),
                         log_last10=float(paper_window[paper_window[:, 0] >= 4000, 1].mean()),
                         n_log_evals=int(len(paper_window)),
                         ours_mean=float(per_seed.mean()), ours_sd_over_seeds=float(per_seed.std(ddof=1)),
                         ours_min=float(per_seed.min()), ours_max=float(per_seed.max()),
                         n_sampling_seeds=len(sseeds), success_rate=succ,
                         frac_seeds_at_or_above_logged=float((per_seed >= logged).mean())))
    m, lo, hi = mean_ci(run)
    # uncertainty from sampling noise alone (test states fixed): s.e. of the mean over sampling seeds
    se_noise = float(np.sqrt(sum((r["ours_sd_over_seeds"] ** 2) / r["n_sampling_seeds"] for r in rows)) / len(rows))
    report[arch] = dict(paper_best=PAPER[arch][0], paper_last10=PAPER[arch][1], ours_se_sampling=se_noise,
                        sd_single_eval=[min(r["ours_sd_over_seeds"] for r in rows), max(r["ours_sd_over_seeds"] for r in rows)],
                        log_mean_of_max=float(np.mean([r["log_max"] for r in rows])),
                        log_mean_of_last10=float(np.mean([r["log_last10"] for r in rows])),
                        logged_mean_of_released=float(np.mean([r["logged_at_epoch"] for r in rows])),
                        ours_mean=m, ours_ci=[lo, hi], per_ckpt=rows,
                        success_rate=float(np.mean([r["success_rate"] for r in rows])))
    print(f"== {arch}: paper best/last10 {PAPER[arch]}  logs: mean-of-max {report[arch]['log_mean_of_max']:.4f} "
          f"last10 {report[arch]['log_mean_of_last10']:.4f} released-ckpt logged {report[arch]['logged_mean_of_released']:.4f}")
    print(f"   ours (DDPM-100, {rows[0]['n_sampling_seeds']} sampling seeds x 150 states): {m:.4f} [{lo:.4f}, {hi:.4f}]  success {report[arch]['success_rate']:.3f}")
    for r in rows:
        print(f"   {r['ckpt']} epoch {r['epoch']:4d}: logged {r['logged_at_epoch']:.4f} (rank {r['rank_of_released_in_log']} of {r['n_log_evals']}; "
              f"ten neighbouring evaluations {r['logged_neighbours_mean']:.4f}) | ours {r['ours_mean']:.4f} "
              f"(sd over seeds {r['ours_sd_over_seeds']:.4f}, range {r['ours_min']:.3f}-{r['ours_max']:.3f}, "
              f"P[seed >= logged] {r['frac_seeds_at_or_above_logged']:.2f}) | log max {r['log_max']:.4f} last10 {r['log_last10']:.4f}")
out.write_text(json.dumps(report, indent=1))
