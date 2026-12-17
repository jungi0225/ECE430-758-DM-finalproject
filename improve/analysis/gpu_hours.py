"""GPU occupancy of this folder's experiments: union of the wall-clock intervals of all runs on GPU 2."""
import json, pathlib, datetime, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
iv = []
for line in (ROOT / "logs" / "gpu_time.log").read_text().splitlines():
    m = re.match(r"(\S+) gpu=\S+ name=\S+ seconds=(\d+)", line)
    if m:
        end = datetime.datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
        iv.append((end - datetime.timedelta(seconds=int(m.group(2))), end))
# runs started directly with run.py (not through launch.sh) and diagnostics are covered by their result files
for f in ROOT.glob("results/**/*.json"):
    try:
        r = json.loads(f.read_text()).get("resources")
    except Exception:
        continue
    if r and "start_utc" in r:
        iv.append((datetime.datetime.fromisoformat(r["start_utc"]), datetime.datetime.fromisoformat(r["end_utc"])))
iv.sort()
total, cur_s, cur_e = 0.0, None, None
for s, e in iv:
    if cur_e is None or s > cur_e:
        if cur_e is not None:
            total += (cur_e - cur_s).total_seconds()
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
if cur_e is not None:
    total += (cur_e - cur_s).total_seconds()
sum_all = sum((e - s).total_seconds() for s, e in iv)
print(json.dumps({"union_hours": round(total / 3600, 2), "first": str(iv[0][0]), "last": str(iv[-1][1]),
                  "n_intervals": len(iv)}))
