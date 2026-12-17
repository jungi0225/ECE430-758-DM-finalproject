# Breadth over Depth: Model-Predictive Best-of-K Sampling for Diffusion Policy on Push-T

Mini-project for *430.758 Generative Diffusion Models* (Fall 2026): reproduce one method, extend it
one step, write a four-page report. `bash make_paper.sh` rebuilds the report (`paper/main.pdf`)
from the stored results; the submitted PDF itself is not stored here.

**Reproduction.** Diffusion Policy (Chi et al., RSS 2023) on the Push-T state task, from the six
checkpoints released by the authors. With 20 sampling seeds the policies score 0.909 (CNN) and
0.927 (Transformer). The published 0.95 is the mean of each run's best of 90 training-time
evaluations; the public training logs reproduce it (0.946 / 0.955), and re-evaluating the same
weights with fresh sampling noise shows that it is a selection effect: the released epochs rank
1st to 4th of 90 in their logs, while the ten logged evaluations next to each of them average
within 0.008 of the re-evaluation.

**Extension.** Is the denoising budget of one decision better spent on depth (more steps for one
action chunk) or on breadth (several few-step chunks), once candidates can be ranked?

| held-out initial states, score / success rate | NFE per decision | CNN | Transformer |
|---|---|---|---|
| DDPM, 1 x 100 steps (baseline) | 100 | 0.921 / 65% | 0.917 / 32% |
| DPM-Solver++, 1 x 20 steps | 20 | 0.907 / 62% | 0.925 / 34% |
| best of 8 x 10 steps, ranked by a model look-ahead | 80 | **0.974 / 89%** | **0.986 / 74%** |
| best of 16 x 5 steps, ranked by a model look-ahead | 80 | 0.981 / 95% | 0.994 / 85% |
| best of 8 x 10 steps, ranked by the policy's own predicted observations | 80 | 0.857 / 53% | n/a |

The ranking signal is a short look-ahead in a dynamics model: the Push-T simulator re-initialised
from the two observation frames the policy receives. The method is therefore model-predictive
control with a diffusion proposal, not a better behaviour-cloned policy.

## Layout

```
paper/                 report: main.tex, refs.bib, generated numbers.tex / tab_*.tex, figs/
improve/dpx/           evaluation harness (samplers, planner, environment pool, statistics)
improve/methods/       every method configuration that was run (JSON)
improve/protocol_final.json   confirmatory protocol, frozen before the runs it describes
improve/results/       one JSON per (architecture, checkpoint, method): every episode with its seeds and score
improve/analysis/      scripts for tables and figures; analysis/out/ holds their outputs
improve/tests/         parity with the authors' sampler and environment, look-ahead fidelity
setup.sh, tools/, assets.json, requirements*.txt     environment, upstream code, checkpoints
make_paper.sh          all tables, figures and numbers of the report from the stored results
```

The authors' code and checkpoints are not redistributed here; `setup.sh` fetches them.
More detail on the harness and on the development runs: [`improve/README.md`](improve/README.md).

## Setup

Linux with an NVIDIA GPU (about 2 GB of GPU memory is used), Python 3.10 with the `venv` module,
`git`, `curl`, and about 12 GB of disk.

```bash
git clone https://github.com/jungi0225/ECE430-758-DM-finalproject.git
cd ECE430-758-DM-finalproject
bash setup.sh                      # or: PYTHON=/path/to/python3.10 bash setup.sh
```

This creates `.venv` with the pinned packages, clones
[real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) at commit
`5ba07ac`, and downloads the six released checkpoints and the public training logs (3.7 GB,
verified by SHA-256). The GPU is chosen with `CUDA_VISIBLE_DEVICES` (default: device 0).

```bash
cd improve
../.venv/bin/python tests/parity.py               # harness == authors' sampler (bit-identical actions) and environment
../.venv/bin/python tests/lookahead_fidelity.py   # model look-ahead vs. the real outcome of a chunk
```

## One command per figure and table

All commands run in `improve/` and read the stored per-episode results; none needs the GPU.
`bash make_paper.sh` (in the repository root) runs all of them and rebuilds the PDF.

| Item in the report | Command | Output |
|---|---|---|
| Table 1 (reproduction) | `../.venv/bin/python analysis/repro_table.py results/final_test analysis/out/repro.json` | `analysis/out/repro.json` |
| Figure 1 (re-evaluations vs logged scores) | `../.venv/bin/python analysis/fig_repro.py` | `paper/figs/fig_repro.pdf` |
| Figure 2 (one decision of the planner) | `../.venv/bin/python analysis/fig_method.py` | `paper/figs/fig_method.pdf` |
| Table 2 (all methods, both state sets) | `../.venv/bin/python analysis/final_summary.py > analysis/out/final_summary.txt` | `analysis/out/final_summary.{json,txt}` |
| Figure 3 (depth, breadth, fixed budget) | `../.venv/bin/python analysis/fig_budget.py` | `paper/figs/fig_budget.pdf` |
| Figure 4 (ablation, imagination) | `../.venv/bin/python analysis/fig_why.py` | `paper/figs/fig_why.pdf`, `analysis/out/fig_why.json` |
| Section 4, "Remaining failures" | `../.venv/bin/python analysis/failure_anatomy.py` | `analysis/out/failure_anatomy.json` |
| every number in the text, table bodies | `../.venv/bin/python analysis/paper_numbers.py` | `paper/numbers.tex`, `paper/tab_*.tex` |
| the PDF | `bash ../paper/build.sh` | `paper/main.pdf` |

No result of our runs is typed by hand: the LaTeX source refers to keys of `paper/numbers.tex`,
and an unknown key stops the build. `analysis/paper_numbers.py` also asserts the statements that the
report makes in words (for example "grows monotonically").

## Re-running the experiments (GPU)

About 5 GPU-hours on one RTX PRO 6000 for all runs in `improve/`; finished result files are reused, so delete
a file (or a folder under `improve/results/`) to recompute it.

```bash
cd improve
../.venv/bin/python make_final_methods.py 1.5 ddim          # writes the frozen method files (already in methods/)
for a in cnn trf; do
  bash launch.sh $a test 100:120 methods/base.json results/final_test             # baseline on the official test states, 20 sampling seeds
  bash launch.sh $a hold:0:200 100:102 methods/base.json results/final_hold       # baseline on the held-out states
  for m in final_samplers final_mp final_mix; do
    bash launch.sh $a test 100:108 methods/$m.json results/final_test
    bash launch.sh $a hold:0:200 100:102 methods/$m.json results/final_hold
  done
done
bash launch.sh cnn test 100:108 methods/final_cnn_only.json results/final_test    # imagined reward (CNN only)
bash launch.sh cnn hold:0:200 100:102 methods/final_cnn_only.json results/final_hold
for a in cnn trf; do                                                              # traces for the failure analysis (10 min)
  bash launch.sh $a hold:0:200 100:102 methods/traces.json results/traces_hold --traces
done
../.venv/bin/python analysis/imagination_diag.py results/diag/imagination.json 40                 # Figure 4b
../.venv/bin/python analysis/latency.py analysis/out/latency.json methods/latency.json            # ms per decision
../.venv/bin/python analysis/explain_data.py cnn train_1 9600161 100 analysis/out/explain/cnn_train_1_9600161_100.pkl   # episode shown in Figure 2
```

A check that a new run reproduces the stored episodes (baseline and main method on one checkpoint,
800 episodes, about two minutes):

```bash
../.venv/bin/python run.py --arch trf --ckpt train_0 --states hold:0:200 --sseeds 100:102 \
    --methods methods/traces.json --out /tmp/dp_check
../.venv/bin/python tests/check_against_stored.py /tmp/dp_check     # same scores and episode lengths as results/final_hold
```

Keep the full state and seed ranges of the stored runs when checking against them (see *Determinism* below).

## Seeds and configurations

- **Initial states.** `test`: each checkpoint's own 50 test states (4300000-49, 4400000-49,
  4500000-49); `dev`: 9500000-9500199, where every choice was made; `hold`: 9600000-9600199, used
  only by the frozen protocol.
- **Sampling seeds.** test: 100-119 for the baseline, 100-107 otherwise; held-out: 100-101;
  development: 0-3. Every episode draws its noise from its own stream, seeded by (initial state,
  sampling seed) in `dpx/common.py: episode_generator`, so its noise does not depend on the batch
  it runs in.
- **Methods.** `improve/methods/*.json`; `dpx/planner.py: DEFAULTS` documents every key. Each result
  file stores the full specification it was produced with (`spec`), its timestep grid and its
  resource use. `protocol_final.json` lists the hypotheses, the statistics and the SHA-256 of the
  frozen method files.
- **Statistics.** Sampling seeds are averaged per initial state, differences to the baseline are
  paired on (checkpoint, state), and 95% intervals come from 10,000 bootstrap resamples of the
  states (seed 731, `dpx/stats.py`). On the official test set every checkpoint has its own states
  and they are resampled per checkpoint. On the held-out set the three checkpoints share the 200
  states, so the states are resampled jointly for all three. This is one deviation from
  `protocol_final.json`, which specifies per-checkpoint resampling everywhere: that ignores the
  correlation of a state's difficulty across checkpoints and gives narrower intervals (17% in the
  median, up to 40%). `analysis/out/final_summary.json` stores both (`diff_ci` and
  `diff_ci_protocol`); the decisions on H1 and H2 are the same under both
  (`analysis/paper_numbers.py` asserts this).
- **Determinism.** A run with the same states and seeds reproduces the stored episodes exactly:
  re-running the baseline and the main method on the held-out states two weeks after the
  confirmatory runs gave the same length for all 4,800 episodes and the same scores to 1e-15
  (`analysis/failure_anatomy.py` checks this), and so did 1,600 episodes in a freshly built copy of
  this repository (new virtual environment, new clone of the upstream code, re-downloaded
  checkpoints). A run with a *different batch* is not bit-identical: the denoiser is evaluated for
  all active episodes at once, its floating-point output depends slightly on the batch size, and
  contacts amplify such differences. With 16 instead of 400 episodes per batch, 21 of 64 episodes
  changed, 19 of them by less than 0.001 in score.

## Compute

Inference only (released checkpoints and the simulator; no training, no dataset). 5.2 GPU-hours
are logged for the runs in `improve/` (`../.venv/bin/python analysis/gpu_hours.py`); an earlier
environment check and a discarded pilot add less than one hour.

## Use of generative AI

OpenAI Codex set up the software environment and ran a first single-seed evaluation of the released
checkpoints. Claude Code (Anthropic) wrote the evaluation harness and the analysis code in this
repository, ran the experiments, made the figures and tables, and drafted the report. The author
set the goal and the constraints, questioned the method and its cost accounting, and reviewed the
results and the text.

## Third-party material

- Diffusion Policy code and checkpoints: Chi et al., <https://diffusion-policy.cs.columbia.edu>
  (code under the MIT license; fetched by `setup.sh`, not included).
- `paper/neurips_2026.sty`: the official NeurIPS 2026 style file, unmodified. The report is a
  course report typeset with this style, not a NeurIPS submission.
