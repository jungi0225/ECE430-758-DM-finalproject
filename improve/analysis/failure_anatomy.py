"""How do episodes end?  Baseline (ddpm100) and model-predictive best-of-8 (mp_k8) on the held-out states.

  python analysis/failure_anatomy.py      -> analysis/out/failure_anatomy.json

Uses results/traces_hold: the two frozen configurations re-run with per-step traces
(bash launch.sh <arch> hold:0:200 100:102 methods/traces.json results/traces_hold --traces).
The re-run is first checked against the confirmatory files in results/final_hold (same episodes,
same scores), then every episode is described from its trace.

trace columns: cmd_x, cmd_y, agent_x, agent_y, block_x, block_y, block_angle, reward, n_contacts
"""
import json, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
TR, FIN = ROOT / "results" / "traces_hold", ROOT / "results" / "final_hold"
CK = ("train_0", "train_1", "train_2")
GOAL = np.array([256.0, 256.0, np.pi / 4])
# T block of the simulator in body coordinates (PushTEnv.add_tee, scale 30, length 4): bar and stem
TEE = np.array([(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)], dtype=float)
KP_BINS = ((-1, 0.05, "none"), (0.05, 0.9, "partial"), (0.9, 1 - 1e-9, "near"), (1 - 1e-9, 2, "success"))
WALL_LO, WALL_HI = 5.0, 506.0          # wall centre lines of the 512 x 512 workspace
TOUCH = 6.0                            # px: a block vertex this close to a wall centre line is against the wall


def outline(x, y, th):
    c, s = np.cos(th), np.sin(th)
    return TEE @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def wall_gap(x, y, th):
    v = outline(x, y, th)
    return float(min((v - WALL_LO).min(), (WALL_HI - v).min()))


def pose_error(x, y, th):
    """Translation (px, of the block's centroid) and rotation (deg) away from the goal pose."""
    cen = outline(x, y, th).mean(0) - outline(*GOAL).mean(0)
    dth = (th - GOAL[2] + np.pi) % (2 * np.pi) - np.pi
    return float(np.linalg.norm(cen)), float(abs(np.degrees(dth)))


def cls(score):
    for lo, hi, name in KP_BINS:
        if lo < score <= hi or (lo < 0 and score <= hi):
            return name
    raise ValueError(score)


report, numbers, max_dev, n_checked = {}, {}, 0.0, 0
for arch in ("cnn", "trf"):
    for tag in ("ddpm100", "mp_k8"):
        rows = []
        for c in CK:
            r = json.loads((TR / f"{arch}_{c}__{tag}.json").read_text())
            ref = {(e["env_seed"], e["sseed"]): e for e in json.loads((FIN / f"{arch}_{c}__{tag}.json").read_text())["episodes"]}
            tr = np.load(TR / f"{arch}_{c}__{tag}__traces.npz")
            for i, e in enumerate(r["episodes"]):
                q = ref[(e["env_seed"], e["sseed"])]
                assert q["steps"] == e["steps"], "re-run differs from the confirmatory run"
                max_dev = max(max_dev, abs(q["score"] - e["score"])); n_checked += 1
                t = tr[f"t{i}"]
                agent, block, rew, con = t[:, 2:4], t[:, 4:7], t[:, 7], t[:, 8]
                last = slice(max(0, len(t) - 50), len(t))                 # final 5 s
                d_tr, d_rot = pose_error(*block[-1])
                gaps = np.array([wall_gap(*b) for b in block[::5]])
                rows.append(dict(
                    cls=cls(e["score"]), score=e["score"], steps=e["steps"], final=float(rew[-1]),
                    wall_end=wall_gap(*block[-1]) < TOUCH, wall_ever=bool((gaps < TOUCH).any()),
                    wall_frac=float((gaps < TOUCH).mean()),
                    block_path_last=float(np.linalg.norm(np.diff(block[last, :2], axis=0), axis=1).sum()),
                    agent_path_last=float(np.linalg.norm(np.diff(agent[last], axis=0), axis=1).sum()),
                    contact_last=float((con[last] > 0).mean()), contact_frac=float((con > 0).mean()),
                    d_tr=d_tr, d_rot=d_rot,
                    t_first90=int(np.argmax(rew >= 0.9)) / 10.0 if (rew >= 0.9).any() else None))
        n = len(rows)
        out = {"n": n}
        for name in ("success", "near", "partial", "none"):
            sel = [q for q in rows if q["cls"] == name]
            d = {"frac": len(sel) / n, "n": len(sel)}
            if sel:
                for k in ("wall_end", "wall_ever", "wall_frac", "block_path_last", "agent_path_last", "contact_last", "d_tr", "d_rot", "final", "score"):
                    d[k] = float(np.mean([q[k] for q in sel]))
                d["d_tr_median"] = float(np.median([q["d_tr"] for q in sel]))
                d["d_rot_median"] = float(np.median([q["d_rot"] for q in sel]))
                t90 = [q["t_first90"] for q in sel if q["t_first90"] is not None]
                d["t_first90_median"] = float(np.median(t90)) if t90 else None
            out[name] = d
        low = [q for q in rows if q["cls"] in ("none", "partial")]
        out["low"] = {"frac": len(low) / n, "n": len(low),
                      "wall_end": float(np.mean([q["wall_end"] for q in low])) if low else None,
                      "wall_ever": float(np.mean([q["wall_ever"] for q in low])) if low else None,
                      "lost_score_share": float(sum(1 - q["score"] for q in low) / max(sum(1 - q["score"] for q in rows), 1e-12))}
        out["wall_ever_success"] = float(np.mean([q["wall_ever"] for q in rows if q["cls"] == "success"]))
        report[f"{arch}/{tag}"] = out
        k = f"{arch}.{tag}"
        for name in ("success", "near", "partial", "none"):
            numbers[f"{k}.{name}"] = f"{100 * out[name]['frac']:.0f}" if out[name]["frac"] >= 0.095 else f"{100 * out[name]['frac']:.1f}"
        numbers[f"{k}.low"] = f"{100 * out['low']['frac']:.1f}"
        numbers[f"{k}.low.n"] = str(out["low"]["n"])
        numbers[f"{k}.low.share"] = f"{100 * out['low']['lost_score_share']:.0f}"
        if out["low"]["n"]:
            numbers[f"{k}.low.wall"] = f"{100 * out['low']['wall_end']:.0f}"
            numbers[f"{k}.low.wallever"] = f"{100 * out['low']['wall_ever']:.0f}"
        numbers[f"{k}.succ.wallever"] = f"{100 * out['wall_ever_success']:.0f}"
        numbers[f"{k}.none.n"] = str(out["none"]["n"])
        if out["none"]["n"]:
            numbers[f"{k}.none.wall.n"] = str(round(out["none"]["wall_end"] * out["none"]["n"]))
        if out["near"]["n"]:
            numbers[f"{k}.near.tr"] = f"{out['near']['d_tr_median']:.1f}"
            numbers[f"{k}.near.rot"] = f"{out['near']['d_rot_median']:.1f}"
            numbers[f"{k}.near.cov"] = f"{100 * 0.95 * out['near']['score']:.0f}"
            numbers[f"{k}.near.t90"] = f"{out['near']['t_first90_median']:.0f}"
            numbers[f"{k}.near.contact"] = f"{100 * out['near']['contact_last']:.0f}"
        print(f"\n== {arch}/{tag}  n={n}")
        for name in ("success", "near", "partial", "none"):
            d = out[name]
            if not d["n"]:
                print(f"  {name:8s} 0"); continue
            print(f"  {name:8s} {d['n']:4d} ({100 * d['frac']:5.1f}%) | block at a wall at the end {100 * d['wall_end']:3.0f}%, ever {100 * d['wall_ever']:3.0f}% "
                  f"| last 5 s: block path {d['block_path_last']:6.1f} px, pusher path {d['agent_path_last']:6.1f} px, contact {100 * d['contact_last']:3.0f}% "
                  f"| end pose error: {d['d_tr_median']:5.1f} px, {d['d_rot_median']:5.1f} deg (medians) | first >=0.9 at {d['t_first90_median']} s")
        print(f"  low (<0.9): {out['low']['n']} episodes = {100 * out['low']['frac']:.1f}% carry {100 * out['low']['lost_score_share']:.0f}% of the lost score; "
              f"block against a wall at the end in {out['low']['wall_end']}, at some time in {out['low']['wall_ever']} (successes: {out['wall_ever_success']:.2f})")
numbers["rerun.n"] = f"{n_checked:,}".replace(",", "{,}")
numbers["rerun.maxdev"] = f"{max_dev:.0e}"
(HERE / "out" / "failure_anatomy.json").write_text(json.dumps({"numbers": numbers, "report": report, "rerun_max_abs_score_deviation": max_dev,
                                                               "rerun_episodes_checked": n_checked}, indent=1))
print(f"\nre-run vs confirmatory files: {n_checked} episodes, identical lengths, max |score difference| {max_dev:.1e}")
print("wrote", HERE / "out" / "failure_anatomy.json")
