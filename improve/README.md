# improve/ — evaluation harness, experiments and analysis

Inference-only experiments on the six released Push-T (state) checkpoints of Diffusion Policy (CNN
and Transformer, three training seeds each). Setup, the one-command-per-figure table and the seed
conventions are in the [top-level README](../README.md); this file documents the harness.

- Environment: `../.venv`, upstream code `../diffusion_policy` (commit `5ba07ac`, not modified),
  checkpoints `../checkpoints` (CNN) and `../transformer/checkpoints` (Transformer), public training
  logs `../sources` and `../transformer/sources` — all created by `../setup.sh`.
- GPU: `CUDA_VISIBLE_DEVICES` if set; otherwise the index in an optional untracked file `.gpu` in
  this folder; otherwise device 0.

## What is evaluated

One *decision* = one policy query (the policy then executes 8 actions).

| name | what happens in one decision | NFE |
|---|---|---|
| `ddpm100` | upstream sampler: 100-step ancestral sampling, one sample | 100 |
| `ddim_trail_N`, `dpmpp_trail_N`, `anc_trail_N`, `ddim_lead_N` | one sample from an N-step sampler (DDIM / DPM-Solver++(2M) / strided ancestral; trailing or leading timestep grid) | N |
| `mp_kK` | K candidates (DDIM, 10 steps, initial-noise temperature 1.5); every candidate is rolled out in a model simulator; the one whose block keypoints end closest to the goal is executed | 10·K |
| `mp_k4_n20`, `mp_k2_n50`, `mp_k16_n5` | the same with 4×20, 2×50 and 16×5 candidates × steps (the 5-step grid runs from t = 95 to t = 5) | 80–100 |
| `mp_k8_tau1`, `_dpmpp`, `_exec`, `_cov`, `_noise10`, `_radius12` | one ingredient of `mp_k8` changed: no tempering, DPM-Solver++ candidates, look-ahead over the 8 executed actions only, coverage reward, 10 px keypoint noise fed to the model, model with a 12 px pusher (true: 15 px) | 80 |
| `k1_tau`, `medoid_k8`, `rand_k64` | controls: one tempered sample; medoid of 8 candidates (no reward); 64 random straight-line chunks ranked by the model | 10 / 80 / 0 |
| `imagine_k8`, `imagine_k8_tau1` | reward read from the CNN policy's own predicted observations (no simulator), at temperature 1.5 and 1 | 80 |
| `mix3_k9` | 3 candidates from each of the three training seeds, ranked by the model | 90 |

The model simulator is the Push-T simulator re-initialised **from the two observation frames the
policy receives** (block pose by a rigid fit to the 9 keypoints, velocities by finite differences);
no hidden simulator state is read (`dpx/envpool.py: _sim_from_obs`). It predicts the outcome of the
executed chunk to 0.07 px on average (`tests/lookahead_fidelity.py`). The look-ahead covers all
predicted future actions: 15 for the CNN (horizon 16) and 9 for the Transformer (horizon 10).

## Layout

```
dpx/common.py     paths, checkpoint loading (EMA weights), state sets, per-episode noise streams
dpx/envpool.py    process pool of the official environment stack, look-ahead simulator
dpx/sampling.py   DDPM (upstream-equivalent), DDIM(eta), DPM-Solver++(2M), timestep grids
dpx/planner.py    candidates + selection rules; DEFAULTS documents every method key
dpx/rollout.py    batched closed-loop rollouts
dpx/stats.py      paired cluster-bootstrap statistics
run.py            evaluate a methods file on one checkpoint;  launch.sh: three checkpoints in parallel
methods/          every method list that was run (JSON);  make_final_methods.py writes the frozen ones
protocol_final.json   frozen confirmatory protocol (written before the runs it describes)
results/          final_test, final_hold: confirmatory runs;  traces_hold: baseline and mp_k8 re-run with
                  per-step traces;  diag: imagination diagnostics;  dev_*: development sweeps
analysis/         tables and figures;  analysis/out/ holds their outputs
tests/            parity with upstream, look-ahead fidelity, comparison of a new run with the stored results
logs/gpu_time.log wall-clock time of every launch (read by analysis/gpu_hours.py)
```

## Analysis scripts

| script | what it produces |
|---|---|
| `analysis/repro_table.py` | reproduction: paper vs public training logs vs 20-seed re-evaluation (`out/repro.json`) |
| `analysis/final_summary.py` | every method on both state sets with paired bootstrap intervals (`out/final_summary.json`) |
| `analysis/time_to_success.py` | time to reach the goal and compute per episode (`out/time_to_success.json`) |
| `analysis/failure_anatomy.py` | how episodes end, from the traces in `results/traces_hold` (`out/failure_anatomy.json`) |
| `analysis/fig_repro.py`, `fig_method.py`, `fig_budget.py`, `fig_why.py` | Figures 1–4 of the report (`../paper/figs/`) |
| `analysis/paper_numbers.py` | `../paper/numbers.tex` and the table bodies |
| `analysis/imagination_diag.py`, `latency.py`, `explain_data.py` | GPU: imagination diagnostics, ms per decision, the episode shown in Figure 2 |
| `analysis/plot_final.py`, `plot_steps.py`, `plot_imagination.py`, `failure_modes.py`, `mp_failure_diag.py` | exploratory plots and diagnostics used during development |
| `analysis/explain_fig.py` | explanatory figure with Korean labels (needs the WenQuanYi Zen Hei font; not part of the report) |
| `analysis/gpu_hours.py` | GPU occupancy of all runs in this folder |

## Development runs

`results/dev_*` were produced with the same `launch.sh` and the method lists `methods/r1_*.json` …
`r5_*.json` on `dev:0:200` (sampling seeds `0:4`) or `dev:0:100` (`0:2`). All choices (temperature
1.5, the dense keypoint reward, the look-ahead length, K and the number of steps) were made there;
`protocol_final.json` records the development numbers behind each choice.

## Statistics

The initial state is the sampling unit: repeated sampling seeds of a state are averaged, and states
are resampled 10,000 times (seed 731). Differences to the baseline are paired on (checkpoint, state).
Where the checkpoints have their own states (official test set) the states are resampled within
each checkpoint; where they share them (held-out and development sets) the same resampled states
are used for all checkpoints. `protocol_final.json` specifies per-checkpoint resampling everywhere;
`final_summary.json` keeps those intervals as `ci_protocol` / `diff_ci_protocol` next to the
reported ones. `mix3_k9` is a single policy; on the held-out set it is compared with the per-state
average of the three checkpoints' baselines.
