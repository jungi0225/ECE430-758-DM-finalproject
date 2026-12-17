#!/usr/bin/env bash
# One-time setup of the evaluation environment (Linux, NVIDIA GPU, about 12 GB of disk):
#   1. Python 3.10 virtual environment in .venv with the pinned packages
#   2. the authors' Diffusion Policy code at the commit used here (not modified, not redistributed)
#   3. the six released Push-T (state) checkpoints and the public training logs (3.7 GB, checksummed)
#
#   bash setup.sh                         # uses `python3.10`
#   PYTHON=/path/to/python3.10 bash setup.sh
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python3.10}
UPSTREAM_COMMIT=5ba07ac6661db573af695b419a7947ecb704690f

if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON" -m venv .venv
fi
PY="$ROOT/.venv/bin/python"
# gym 0.21 only builds with these old packaging tools and without build isolation
"$PY" -m pip install -q pip==24.0 setuptools==65.5.0 wheel==0.38.4
"$PY" -m pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -q --no-build-isolation -r requirements.txt
"$PY" -m pip check

if [[ ! -d diffusion_policy/.git ]]; then
  git clone -q https://github.com/real-stanford/diffusion_policy.git diffusion_policy
fi
git -C diffusion_policy checkout -q "$UPSTREAM_COMMIT"

"$PY" tools/download_assets.py
echo "setup finished: $("$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())')"
