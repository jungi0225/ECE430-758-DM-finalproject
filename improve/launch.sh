#!/usr/bin/env bash
# Run one methods file on the three checkpoints of one architecture in parallel on one GPU.
#   bash launch.sh <arch> <states> <sseeds> <methods.json> <out_dir> [extra run.py args...]
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
ARCH=$1; STATES=$2; SSEEDS=$3; METHODS=$4; OUT=$5; shift 5
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$( [ -f .gpu ] && cat .gpu || echo 0 )}
mkdir -p logs "$OUT"
NAME=$(basename "$OUT")_${ARCH}
START=$(date -u +%s)
pids=()
for i in 0 1 2; do
  ../.venv/bin/python -u run.py --arch "$ARCH" --ckpt "train_$i" --states "$STATES" --sseeds "$SSEEDS" \
      --methods "$METHODS" --out "$OUT" "$@" > "logs/${NAME}_train_$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
END=$(date -u +%s)
echo "$(date -u +%FT%TZ) gpu=$CUDA_VISIBLE_DEVICES name=$NAME seconds=$((END-START)) rc=$rc" >> logs/gpu_time.log
grep -h "^\[" logs/${NAME}_train_*.log | sort -t_ -k4 || true
exit $rc
