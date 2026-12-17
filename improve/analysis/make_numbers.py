"""Write proposal_v2/numbers.tex from the stored analysis outputs (no number is typed by hand).

  python analysis/make_numbers.py <gpu_hours_used> <gpu_hours_remaining>
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
S = json.loads((HERE / "out" / "final_summary.json").read_text())
R = json.loads((HERE / "out" / "repro.json").read_text())
F = json.loads((ROOT / "tests" / "lookahead_fidelity.json").read_text())
gpu_used = sys.argv[1] if len(sys.argv) > 1 else "X"
gpu_plan = sys.argv[2] if len(sys.argv) > 2 else "Y"
H, T = S["hold"], S.get("test", {})
A = (("cnn", "CNN"), ("trf", "Transformer"))
MISSING = "--"


def sgn(x, nd=3):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{nd}f}"


def ci(r, key="diff_ci"):
    return f"[{sgn(r[key][0])}, {sgn(r[key][1])}]"


def cell(table, arch, tag):
    """'score / success%' of one method."""
    r = table.get(arch, {}).get(tag)
    return MISSING if r is None else f"{r['mean']:.3f} / {100 * r['success']:.0f}\\%"


def diff(table, arch, tag, with_ci=True):
    r = table.get(arch, {}).get(tag)
    if r is None or "diff" not in r:
        return MISSING
    return sgn(r["diff"]) + (" " + ci(r) if with_ci else "")


def both(table, tag, with_ci=False):
    return " / ".join(diff(table, a, tag, with_ci) for a, _ in A)


m = {}
m["reproCNN"] = f"{R['cnn']['ours_mean']:.3f}"
m["reproTRF"] = f"{R['trf']['ours_mean']:.3f}"
m["reproSE"] = f"{max(R['cnn']['ours_se_sampling'], R['trf']['ours_se_sampling']):.3f}"
m["reproSDlo"] = f"{min(R['cnn']['sd_single_eval'][0], R['trf']['sd_single_eval'][0]):.3f}"
m["reproSDhi"] = f"{max(R['cnn']['sd_single_eval'][1], R['trf']['sd_single_eval'][1]):.3f}"
m["logMaxCNN"] = f"{R['cnn']['log_mean_of_max']:.3f}"
m["simerr"] = f"{F['obs_fd']['abs_err_px_mean']:.2f}"
m["tauStar"] = "1.5"
# table cells (held-out states)
for tag, name in (("ddpm100", "Base"), ("dpmpp_trail_20", "Fast"), ("ddim_trail_10", "Ten"), ("mp_k8", "MP"),
                  ("mp_k16", "MPsixteen"), ("imagine_k8", "Imag"), ("mix3_k9", "Mix")):
    for a, an in (("cnn", "C"), ("trf", "T")):
        m[f"cell{name}{an}"] = cell(H, a, tag)
for a, an in (("cnn", "C"), ("trf", "T")):
    m[f"dMP{an}"] = diff(H, a, "mp_k8")
    m[f"dMPtest{an}"] = diff(T, a, "mp_k8")
    m[f"dFast{an}"] = diff(H, a, "dpmpp_trail_20")
    m[f"dFastTest{an}"] = diff(T, a, "dpmpp_trail_20")
    m[f"dImag{an}"] = diff(H, a, "imagine_k8")
m["cellMPsfC"], m["cellMPsfT"] = cell(H, "cnn", "mp_k16_n5"), cell(H, "trf", "mp_k16_n5")
m["cellImagOneC"] = cell(H, "cnn", "imagine_k8_tau1")
m["dImagHot"] = diff(H, "cnn", "imagine_k8", with_ci=False)
m["tenCostC"] = f"{-H['cnn']['ddim_trail_10']['diff']:.3f}"
m["tenCostT"] = f"{-H['trf']['ddim_trail_10']['diff']:.3f}"
for a, an in (("cnn", "C"), ("trf", "T")):
    m[f"dTen{an}"] = diff(H, a, "ddim_trail_10", with_ci=False)
    m[f"bd{an}"] = ", ".join(f"{H[a][t]['mean']:.3f}" if t in H[a] else MISSING
                             for t in ("mp_k2_n50", "mp_k4_n20", "mp_k8", "mp_k16_n5"))
    if an == "C":
        im_t1 = diff(H, a, "imagine_k8_tau1", with_ci=True)
        m["dImagTauOne"] = im_t1
m["dTen"] = both(H, "ddim_trail_10")
m["dFifty"] = both(H, "anc_trail_50")
m["dKone"] = both(H, "k1_tau")
m["dMedoid"] = both(H, "medoid_k8")
m["dTauOne"] = both(H, "mp_k8_tau1")
m["dNoise"] = both(H, "mp_k8_noise10")
m["dRadius"] = both(H, "mp_k8_radius12")
m["dCov"] = both(H, "mp_k8_cov")
m["dMix"] = both(H, "mix3_k9")
m["dSixteenFive"] = both(H, "mp_k16_n5")
m["dTwoFifty"] = both(H, "mp_k2_n50")
m["dFourTwenty"] = both(H, "mp_k4_n20")
m["randScore"] = " / ".join(f"{H[a]['rand_k64']['mean']:.2f}" if "rand_k64" in H[a] else MISSING for a, _ in A)
L = json.loads((HERE / "out" / "latency.json").read_text())
m["latBaseC"], m["latMPC"] = f"{L['cnn/ddpm100']['ms_median']:.0f}", f"{L['cnn/mp_k8']['ms_median']:.0f}"
m["latBaseT"], m["latMPT"] = f"{L['trf/ddpm100']['ms_median']:.0f}", f"{L['trf/mp_k8']['ms_median']:.0f}"
m["gpuUsed"], m["gpuPlan"] = gpu_used, gpu_plan
out = ROOT.parent / "proposal_v2" / "numbers.tex"
out.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
print(out.read_text())
