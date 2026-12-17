"""Download the released Diffusion Policy checkpoints and public training logs listed in assets.json.

  python tools/download_assets.py            # all 12 files (3.7 GB)
  python tools/download_assets.py --verify   # only check what is already on disk

Every file is checked against the byte count and SHA-256 in assets.json; a finished file is never
downloaded again.  Large files are fetched in parallel byte ranges because a single connection to
the authors' server is slow; interrupted downloads resume from the parts already on disk.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHUNK = 8 * 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()


def ok(item):
    p = ROOT / item["path"]
    return p.exists() and p.stat().st_size == item["bytes"] and sha256(p) == item["sha256"]


def curl(url, dest, byte_range=None):
    cmd = ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "--connect-timeout", "30", "-o", str(dest)]
    if byte_range:
        cmd += ["--range", f"{byte_range[0]}-{byte_range[1]}"]
    subprocess.run(cmd + [url], check=True)


def fetch(item):
    dest = ROOT / item["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if ok(item):
        return f"ok      {item['path']}"
    size, url = item["bytes"], item["url"]
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(exist_ok=True)

    def part(start):
        end = min(start + CHUNK, size) - 1
        p = parts / str(start)
        if p.exists() and p.stat().st_size == end - start + 1:
            return
        tmp = p.with_suffix(".tmp")
        curl(url, tmp, (start, end))
        if tmp.stat().st_size != end - start + 1:
            raise RuntimeError(f"short read for {item['path']} at byte {start}")
        tmp.rename(p)

    starts = list(range(0, size, CHUNK))
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(part, starts))
    tmp = dest.with_name(dest.name + ".part")
    with tmp.open("wb") as out:
        for s in starts:
            with (parts / str(s)).open("rb") as src:
                shutil.copyfileobj(src, out)
    tmp.rename(dest)
    shutil.rmtree(parts)
    if not ok(item):
        raise RuntimeError(f"checksum mismatch for {item['path']}")
    return f"fetched {item['path']} ({size / 1e6:.0f} MB)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="check existing files, download nothing")
    args = ap.parse_args()
    items = json.loads((ROOT / "assets.json").read_text())["files"]
    if args.verify:
        bad = [it["path"] for it in items if not ok(it)]
        print(f"{len(items) - len(bad)}/{len(items)} files present and verified")
        for b in bad:
            print("  missing or different:", b)
        sys.exit(1 if bad else 0)
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for msg in pool.map(fetch, items):
            print(msg, flush=True)
    print(f"all {len(items)} files verified")


if __name__ == "__main__":
    main()
