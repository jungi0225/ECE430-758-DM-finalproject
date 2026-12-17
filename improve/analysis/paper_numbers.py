"""Write every result that the report quotes from the stored analysis outputs (no result of our runs is typed by hand).

  python analysis/paper_numbers.py      -> paper/numbers.tex, paper/tab_repro.tex, paper/tab_main.tex

In the LaTeX source a number is written as \\N{key}; an unknown key stops the build.
Inputs: analysis/out/{final_summary,repro,latency,time_to_success,failure_anatomy}.json,
        tests/lookahead_fidelity.json, results/diag/imagination.json, logs/gpu_time.log
"""
import json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = ROOT.parent / "paper"
OUT = HERE / "out"
S = json.loads((OUT / "final_summary.json").read_text())
R = json.loads((OUT / "repro.json").read_text())
L = json.loads((OUT / "latency.json").read_text())
T = json.loads((OUT / "time_to_success.json").read_text())
F = json.loads((ROOT / "tests" / "lookahead_fidelity.json").read_text())
I = json.loads((ROOT / "results" / "diag" / "imagination.json").read_text())
ARCHS = ("cnn", "trf")
N = {}


def sgn(x, nd=3):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{nd}f}"


def ci(lo, hi, nd=3, signed=True):
    f = (lambda v: sgn(v, nd)) if signed else (lambda v: f"{v:.{nd}f}")
    return f"[{f(lo)}, {f(hi)}]"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"


# ------------------------------------------------------------------ confirmatory results
for split, key in (("hold", "h"), ("test", "t")):
    for a in ARCHS:
        for tag, r in S[split][a].items():
            k = f"{key}.{a}.{tag}"
            N[k + ".score"] = f"{r['mean']:.3f}"
            N[k + ".sci"] = ci(*r["ci"], signed=False)
            N[k + ".succ"] = pct(r["success"])
            N[k + ".cat"] = pct(r["catastrophic"], 1)
            N[k + ".n"] = f"{r['n']:,}".replace(",", "{,}")
            if "diff" in r:
                N[k + ".d"] = sgn(r["diff"])
                N[k + ".dabs"] = f"{abs(r['diff']):.3f}"            # size of the difference, for "loses ..." / "gains ..."
                N[k + ".dlo"] = sgn(r["diff_ci"][0])
                N[k + ".dhi"] = sgn(r["diff_ci"][1])
                N[k + ".ci"] = ci(*r["diff_ci"])
                N[k + ".dci"] = f"{sgn(r['diff'])} {ci(*r['diff_ci'])}"
                N[k + ".dsucc"] = ("$+$" if r["success_diff"] >= 0 else "$-$") + f"{abs(100 * r['success_diff']):.0f}"

# best single-sample few-step sampler relative to the 100-step baseline (held-out states)
import re
FEW = re.compile(r"(ddim_trail|ddim_lead|dpmpp_trail|anc_trail)_\d+|ddim5_s95_e5")
best = max(((r["diff"], a, tag) for a in ARCHS for tag, r in S["hold"][a].items() if FEW.fullmatch(tag)), key=lambda t: t[0])
r = S["hold"][best[1]][best[2]]
N["depth.best.abs"] = f"{r['diff']:.3f}"
N["depth.best.dci"] = f"{sgn(r['diff'])} {ci(*r['diff_ci'])}"
N["depth.best.steps"] = best[2].rsplit("_", 1)[1]
assert best[1] == "trf" and best[2].startswith("dpmpp_trail"), best     # the text names this configuration
N["depth.cnn.best"] = sgn(max(r["diff"] for tag, r in S["hold"]["cnn"].items() if FEW.fullmatch(tag)))
assert max(r["diff"] for tag, r in S["hold"]["cnn"].items() if FEW.fullmatch(tag)) < 0     # "no few-step sampler improves the CNN there" (held-out)

# how much narrower the protocol's per-checkpoint resampling is than the joint resampling that is reported
_nar = [1 - (r["diff_ci_protocol"][1] - r["diff_ci_protocol"][0]) / (r["diff_ci"][1] - r["diff_ci"][0])
        for a in ARCHS for tag, r in S["hold"][a].items() if "diff" in r]
N["ci.narrow.max"] = pct(max(_nar))
N["ci.narrow.median"] = pct(sorted(_nar)[len(_nar) // 2])
# the frozen decision rules under both kinds of interval: H1 (lower bound > -0.01), H2 (lower bound > 0)
for a in ARCHS:
    for key in ("diff_ci", "diff_ci_protocol"):
        h1 = S["hold"][a]["dpmpp_trail_20"][key][0] > -0.01
        h2 = S["hold"][a]["mp_k8"][key][0] > 0
        assert h1 == (a == "trf") and h2, (a, key, h1, h2)       # the text states exactly this outcome
# further outcomes that the text states in words
for a in ARCHS:
    H = S["hold"][a]
    budget = [H[t]["mean"] for t in ("ddpm100", "mp_k2_n50", "mp_k4_n20", "mp_k8", "mp_k16_n5")]
    assert budget == sorted(budget), (a, budget)                 # "the score grows monotonically" at a fixed budget
    assert S["test"][a]["mp_k8"]["diff_ci"][0] > 0               # the gain "recurs on the official test states"
    for t in ("mp_k8_radius12", "mp_k8_noise10"):                # a degraded model "retains most of the score gain
        assert H[t]["diff"] > 0.5 * H["mp_k8"]["diff"], (a, t)   # but at most a fifth of the gain in success rate"
        assert H[t]["success"] - H["ddpm100"]["success"] <= 0.2 * (H["mp_k8"]["success"] - H["ddpm100"]["success"]), (a, t)
    assert H["k1_tau"]["diff_ci"][1] < 0 and H["medoid_k8"]["diff_ci"][1] < 0 and H["rand_k64"]["diff_ci"][1] < 0
    assert 0 < H["mp_k8_tau1"]["diff"] < H["mp_k8"]["diff"]     # without tempering "the gain shrinks"
C = S["hold"]["cnn"]
assert C["mp_k8_cov"]["diff_ci"][1] < 0                          # coverage reward: "the CNN falls below the baseline"
assert C["imagine_k8_tau1"]["diff_ci"][1] < 0 and C["imagine_k8_tau1"]["mean"] < C["ddim_trail_10"]["mean"]
assert C["imagine_k8_tau1"]["mean"] > C["imagine_k8"]["mean"]   # "even the better variant" is the one without tempering
assert C["mp_k8_noise10"]["success"] < C["ddpm100"]["success"]   # with model noise the CNN succeeds less often than the baseline

# ------------------------------------------------------------------ reproduction
for a in ARCHS:
    r = R[a]
    N[f"r.{a}.ours"] = f"{r['ours_mean']:.3f}"
    N[f"r.{a}.ci"] = ci(*r["ours_ci"], signed=False)
    N[f"r.{a}.succ"] = pct(r["success_rate"])
    N[f"r.{a}.logmax"] = f"{r['log_mean_of_max']:.3f}"
    N[f"r.{a}.loglast"] = f"{r['log_mean_of_last10']:.3f}"
    N[f"r.{a}.logrel"] = f"{r['logged_mean_of_released']:.3f}"
    N[f"r.{a}.paperbest"] = f"{r['paper_best']:.2f}"
    N[f"r.{a}.paperlast"] = f"{r['paper_last10']:.2f}"
    N[f"r.{a}.gap"] = f"{r['paper_best'] - r['ours_mean']:.2f}"
    N[f"r.{a}.epochs"] = ", ".join(str(c["epoch"]) for c in r["per_ckpt"])
    N[f"r.{a}.nabove"] = str(sum(round(c["frac_seeds_at_or_above_logged"] * c["n_sampling_seeds"]) for c in r["per_ckpt"]))
    N[f"r.{a}.nseeds"] = str(sum(c["n_sampling_seeds"] for c in r["per_ckpt"]))
    N[f"r.{a}.cihalf"] = f"{(r['ours_ci'][1] - r['ours_ci'][0]) / 2:.2f}"
import math
_gap = max(abs(c["logged_neighbours_mean"] - c["ours_mean"]) for a in ARCHS for c in R[a]["per_ckpt"])
N["r.nb.maxgap"] = f"{math.ceil(_gap * 1000) / 1000:.3f}"          # "within ..." -> rounded up
N["r.rank.worst"] = str(max(c["rank_of_released_in_log"] for a in ARCHS for c in R[a]["per_ckpt"]))
N["r.se"] = f"{max(R[a]['ours_se_sampling'] for a in ARCHS):.3f}"
N["r.sdlo"] = f"{min(R[a]['sd_single_eval'][0] for a in ARCHS):.3f}"
N["r.sdhi"] = f"{max(R[a]['sd_single_eval'][1] for a in ARCHS):.3f}"
N["r.nclean"] = str(sum(c["frac_seeds_at_or_above_logged"] == 0 for a in ARCHS for c in R[a]["per_ckpt"]))
# the other checkpoints: number of re-evaluations that lie below the logged score, e.g. "18 and 16"
_below = [round((1 - c["frac_seeds_at_or_above_logged"]) * c["n_sampling_seeds"]) for a in ARCHS for c in R[a]["per_ckpt"]
          if c["frac_seeds_at_or_above_logged"] > 0]
assert len(_below) == 2 and all(c["n_sampling_seeds"] == 20 for a in ARCHS for c in R[a]["per_ckpt"])
N["r.partial.below"] = " and ".join(str(b) for b in _below)
N["r.nevals"] = str(R["cnn"]["per_ckpt"][0]["n_log_evals"])

# ------------------------------------------------------------------ latency, time to success
for a in ARCHS:
    for tag in ("ddpm100", "dpmpp_trail_20", "ddim_trail_10", "k8_denoise_only", "mp_k8", "mp_k16_n5", "mp_k16"):
        N[f"lat.{a}.{tag}"] = f"{L[f'{a}/{tag}']['ms_median']:.0f}"
    N[f"lat.{a}.look"] = f"{L[f'{a}/mp_k8']['ms_median'] - L[f'{a}/k8_denoise_only']['ms_median']:.0f}"
    N[f"lat.{a}.speedup"] = f"{L[f'{a}/ddpm100']['ms_median'] / L[f'{a}/mp_k8']['ms_median']:.1f}"
    t = T[f"hold/{a}"]
    for sec in ("10", "20", "30"):
        N[f"tt.{a}.base{sec}"] = pct(t["baseline"]["solved_within_s"][sec])
        N[f"tt.{a}.mp{sec}"] = pct(t["method"]["solved_within_s"][sec])
    b = t["both_succeed"]
    N[f"tt.{a}.both.n"] = str(b["n"])
    N[f"tt.{a}.both.base"] = f"{b['baseline_s_mean']:.1f}"
    N[f"tt.{a}.both.mp"] = f"{b['method_s_mean']:.1f}"
    N[f"tt.{a}.both.d"] = sgn(b["diff_s"], 1)
    N[f"tt.{a}.both.ci"] = ci(*b["diff_ci"], nd=1)
    c = t["both_succeed_with_compute"]
    N[f"tt.{a}.total.base"] = f"{c['baseline_total_s_mean']:.1f}"
    N[f"tt.{a}.total.mp"] = f"{c['method_total_s_mean']:.1f}"

# ------------------------------------------------------------------ model fidelity, imagination
f = F["obs_fd"]
N["fid.mean"] = f"{f['abs_err_px_mean']:.2f}"
N["fid.p99"] = f"{f['p99']:.1f}"
N["fid.n"] = f"{f['n']:,}".replace(",", "{,}")
N["fid.move"] = f"{f['mean_actual_change_px']:.1f}"
j = I["joint"]
N["im.n"] = f"{I['n_decisions']:,}".replace(",", "{,}")
N["im.pred"] = f"{-j['predicted_change_of_selected_px']:.1f}"
N["im.true"] = f"{-j['true_change_of_selected_px']:.1f}"
N["im.ratio"] = f"{j['predicted_change_of_selected_px'] / j['true_change_of_selected_px']:.1f}"
assert 2.5 <= j["predicted_change_of_selected_px"] / j["true_change_of_selected_px"] < 3.5     # "overstate progress threefold"
N["im.first"] = f"{-I['first_candidate']['true_change_px']:.1f}"
N["im.oracle"] = f"{-I['oracle']['true_change_of_selected_px']:.1f}"
N["im.spearman"] = f"{j['spearman_within_decision_informative']:.2f}"
N["im.top"] = pct(j["top1_agreement_informative"])
N["im.clip"] = pct(json.loads((OUT / "fig_why.json").read_text())["scatter_points_outside_axes"])   # written by fig_why.py

# ------------------------------------------------------------------ failure anatomy (analysis/failure_anatomy.py)
fa = OUT / "failure_anatomy.json"
if fa.exists():
    for k, v in json.loads(fa.read_text())["numbers"].items():
        N["fa." + k] = v
    for a in ARCHS:                                              # "most remaining failures of the planner are near-misses"
        assert float(N[f"fa.{a}.mp_k8.near"]) > (100 - float(N[f"fa.{a}.mp_k8.success"])) / 2, a

# ------------------------------------------------------------------ compute
g = json.loads(subprocess.run([sys.executable, str(HERE / "gpu_hours.py")], capture_output=True, text=True).stdout.strip().splitlines()[-1])
N["gpu.hours"] = f"{g['union_hours']:.1f}"

PAPER.mkdir(exist_ok=True)
lines = ["% generated by improve/analysis/paper_numbers.py -- do not edit\n",
         "\\makeatletter\n",
         "\\newcommand{\\N}[1]{\\ifcsname N@#1\\endcsname\\csname N@#1\\endcsname\\else"
         "\\PackageError{numbers}{unknown number key #1}{}\\textbf{??}\\fi}\n"]
lines += [f"\\expandafter\\def\\csname N@{k}\\endcsname{{{v}}}\n" for k, v in sorted(N.items())]
lines.append("\\makeatother\n")
(PAPER / "numbers.tex").write_text("".join(lines))

# ------------------------------------------------------------------ Table 1: reproduction
rows = []
for a, name in (("cnn", "CNN"), ("trf", "Transformer")):
    rows.append(f"{name} & {N[f'r.{a}.paperbest']} / {N[f'r.{a}.paperlast']} & {N[f'r.{a}.logmax']} / {N[f'r.{a}.loglast']} & "
                f"\\textbf{{{N[f'r.{a}.ours']}}} {N[f'r.{a}.ci']} \\\\")
(PAPER / "tab_repro.tex").write_text("% generated by improve/analysis/paper_numbers.py\n" + "\n".join(rows) + "\n")

# ------------------------------------------------------------------ Table 2: main results
def cells(split, tag, bold=False):
    out = []
    for a in ARCHS:
        k = f"{split}.{a}.{tag}"
        if k + ".score" not in N:
            out.append("\\multicolumn{3}{c}{not applicable}")
            continue
        sc = N[k + ".score"]
        out.append(f"{sc} & {N[k + '.succ']} & {N.get(k + '.dci', '--')}")
    return " & ".join(out)


MAIN = [("ddpm100", "DDPM $1{\\times}100$ (baseline)", 100, False),
        ("dpmpp_trail_20", "DPM-Solver++ $1{\\times}20$", 20, False),
        ("ddim_trail_10", "DDIM $1{\\times}10$", 10, False),
        ("mp_k8", "Best of $8{\\times}10$, model", 80, True),
        ("mp_k16_n5", "Best of $16{\\times}5$, model", 80, False),
        ("imagine_k8_tau1", "Best of $8{\\times}10$, imagined", 80, False)]
body = ["\\multicolumn{8}{@{}l}{\\emph{Held-out initial states} (200 states $\\times$ 3 checkpoints $\\times$ 2 sampling seeds)}\\\\"]
body += [f"{name} & {nfe} & {cells('h', tag, bold)} \\\\" for tag, name, nfe, bold in MAIN]
body.append("\\addlinespace[2pt]")
body.append("\\multicolumn{8}{@{}l}{\\emph{Official test states} (50 states $\\times$ 3 checkpoints $\\times$ 8 sampling seeds; baseline 20 seeds)}\\\\")
body += [f"{name} & {nfe} & {cells('t', tag, bold)} \\\\" for tag, name, nfe, bold in (MAIN[0], MAIN[3])]
(PAPER / "tab_main.tex").write_text("% generated by improve/analysis/paper_numbers.py\n" + "\n".join(body) + "\n")
print(f"wrote {len(N)} numbers to {PAPER / 'numbers.tex'}, tables to tab_repro.tex and tab_main.tex")
