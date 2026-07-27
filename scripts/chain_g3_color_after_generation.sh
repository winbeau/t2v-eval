#!/usr/bin/env bash
# Wait for an existing paired G3 generation job, then run the CPU-only colour
# drift evaluation. VBench is intentionally skipped because it is a separate,
# long GPU allocation.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

GEN_PID=${1:?usage: chain_g3_color_after_generation.sh <generation_pid> <video_root> [output_dir]}
VIDEO_ROOT=${2:?usage: chain_g3_color_after_generation.sh <generation_pid> <video_root> [output_dir]}
OUT=${3:-outputs/g3-rcm-30s-color-only}
EXPECTED_PER_GROUP=${EXPECTED_PER_GROUP:-128}

mkdir -p "$OUT"
echo "[color-chain] waiting for generation pid $GEN_PID at $(date)"
while kill -0 "$GEN_PID" 2>/dev/null; do
    sleep 60
done
echo "[color-chain] generation exited at $(date)"

for group in rcm-baseline rcm-pyramid; do
    n=$(find "$VIDEO_ROOT/$group" -maxdepth 1 -name 'video_*.mp4' -size +0 | wc -l)
    echo "[color-chain] $group: $n/$EXPECTED_PER_GROUP videos"
    [[ "$n" -eq "$EXPECTED_PER_GROUP" ]] || {
        echo "[color-chain] FAILED: incomplete generation for $group" >&2
        exit 1
    }
done

EXPECTED_PER_GROUP="$EXPECTED_PER_GROUP" SKIP_VBENCH=1 \
    ./scripts/run_g3_rcm_eval.sh \
    "$VIDEO_ROOT" configs/rcm-g3-30s.yaml "$OUT" 0,1,2,3

echo "[color-chain] ALL DONE $(date)"
