"""Compare freshly computed result files with the stored confirmatory results, episode by episode.

  python tests/check_against_stored.py <new_results_dir> [stored_dir ...]

Episodes are matched on (architecture, checkpoint, method, initial state, sampling seed) in
results/final_hold and results/final_test (or the given folders).  A run reproduces the stored
episodes exactly when it uses the same states and sampling seeds as the stored run, e.g.
`--states hold:0:200 --sseeds 100:102`: the noise of an episode never depends on the batch, but the
denoiser's floating-point output depends slightly on the batch size, so a smaller batch changes
some episodes.
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parents[1]
new = pathlib.Path(sys.argv[1])
stored = [pathlib.Path(p) for p in sys.argv[2:]] or [HERE / "results" / "final_hold", HERE / "results" / "final_test"]
n = n_len = 0
worst = 0.0
for f in sorted(new.glob("*.json")):
    r = json.loads(f.read_text())
    ref = {}
    for d in stored:
        g = d / f.name
        if g.exists():
            q = json.loads(g.read_text())
            if q["spec"]["method"] == r["spec"]["method"]:
                ref.update({(e["env_seed"], e["sseed"]): e for e in q["episodes"]})
    m = 0
    for e in r["episodes"]:
        q = ref.get((e["env_seed"], e["sseed"]))
        if q is None:
            continue
        m += 1
        worst = max(worst, abs(q["score"] - e["score"]))
        n_len += q["steps"] != e["steps"]
    n += m
    print(f"{f.name}: {m} of {len(r['episodes'])} episodes found in the stored results")
print(f"{n} episodes compared: max |score difference| {worst:.1e}, episodes with a different length: {n_len}")
sys.exit(0 if n and worst < 1e-9 and n_len == 0 else 1)
