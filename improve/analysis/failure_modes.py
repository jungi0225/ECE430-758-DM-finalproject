"""Describe how baseline episodes fail, from the recorded per-step traces.

trace columns: cmd_x, cmd_y, agent_x, agent_y, block_x, block_y, block_angle, reward, n_contacts
"""
import sys, json, pathlib
import numpy as np

out = pathlib.Path(sys.argv[1])
tag = sys.argv[2] if len(sys.argv) > 2 else "ddpm100"
for arch in ("cnn", "trf"):
    rows = []
    for c in ("train_0", "train_1", "train_2"):
        f = out / f"{arch}_{c}__{tag}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        tr = np.load(out / f"{arch}_{c}__{tag}__traces.npz")
        for i, e in enumerate(r["episodes"]):
            t = tr[f"t{i}"]
            agent, block, rew, con = t[:, 2:4], t[:, 4:6], t[:, 7], t[:, 8]
            last = slice(max(0, len(t) - 100), len(t))
            rows.append(dict(
                ckpt=c, env_seed=e["env_seed"], sseed=e["sseed"], score=e["score"], steps=e["steps"],
                final=float(rew[-1]), argmax=int(rew.argmax()),
                contact_frac=float((con > 0).mean()),
                first_contact=int(np.argmax(con > 0)) if (con > 0).any() else -1,
                agent_path_last=float(np.linalg.norm(np.diff(agent[last], axis=0), axis=1).sum()),
                block_path_last=float(np.linalg.norm(np.diff(block[last], axis=0), axis=1).sum()),
                contact_last=float((con[last] > 0).mean()),
                agent_end=agent[-1].round(0).tolist(), block_end=block[-1].round(0).tolist(),
                cmd_oob=float(((t[:, :2] < 0) | (t[:, :2] > 512)).any(1).mean()),
                agent_block_dist_end=float(np.linalg.norm(agent[-1] - block[-1])),
            ))
    if not rows:
        continue
    s = np.array([r["score"] for r in rows])
    print(f"\n===== {arch}: n={len(rows)} mean={s.mean():.4f}  success={np.mean(s>=1):.3f}")
    bins = [(-1, 0.05, "catastrophic <0.05"), (0.05, 0.5, "low 0.05-0.5"), (0.5, 0.9, "mid 0.5-0.9"),
            (0.9, 0.9999999, "near-miss 0.9-1"), (0.9999999, 2, "success")]
    for lo, hi, name in bins:
        sel = [r for r in rows if lo < r["score"] <= hi] if lo >= 0 else [r for r in rows if r["score"] <= hi]
        if not sel:
            continue
        loss = sum(1 - r["score"] for r in sel) / len(rows)
        def m(k):
            return np.mean([r[k] for r in sel])
        print(f"  {name:20s} n={len(sel):4d} ({len(sel)/len(rows):6.1%})  lost score={loss:.4f}  steps={m('steps'):6.1f} "
              f"final={m('final'):.3f} contact={m('contact_frac'):.2f} agent_path_last100={m('agent_path_last'):7.1f} "
              f"block_path_last100={m('block_path_last'):6.1f} contact_last100={m('contact_last'):.2f}")
    cat = sorted([r for r in rows if r["score"] <= 0.5], key=lambda r: r["score"])
    print("  examples of low episodes (score, ckpt, env_seed, sseed, final, contact_frac, first_contact, "
          "agent_path_last100, block_path_last100, agent_end, block_end, cmd_oob):")
    for r in cat[:24]:
        print("   ", round(r["score"], 3), r["ckpt"], r["env_seed"], r["sseed"], round(r["final"], 3),
              round(r["contact_frac"], 2), r["first_contact"], round(r["agent_path_last"], 1),
              round(r["block_path_last"], 1), r["agent_end"], r["block_end"], round(r["cmd_oob"], 2))
    # how reproducible is failure across sampling seeds of the same initial state?
    by = {}
    for r in rows:
        by.setdefault((r["ckpt"], r["env_seed"]), []).append(r["score"])
    v = np.array([np.mean(x) for x in by.values()])
    w = np.array([np.var(x) for x in by.values()])
    print(f"  variance decomposition: between-state var={v.var():.4f}  within-state (sampling) var={w.mean():.4f}")
    nfail = np.array([sum(xx < 0.5 for xx in x) for x in by.values()])
    print("  #low-score seeds per state (of %d): " % len(next(iter(by.values()))),
          {int(k): int((nfail == k).sum()) for k in np.unique(nfail)})
