#!/usr/bin/env bash
# Run the three non-VBench metrics over a main-table video tree, sharded across
# GPUs, and merge each metric's shards into one CSV.
#
#   ./scripts/run_extra_metrics.sh <video-root> <output-dir> [gpus] [metrics]
#
#   DOVER_ROOT=/path/to/DOVER VIDEOALIGN_ROOT=/path/to/VideoAlign \
#   ./scripts/run_extra_metrics.sh \
#       /path/to/local/main-table-30s \
#       /path/to/outputs/main-table-30s \
#       0,1,2,3 \
#       "nriqa dover videoreward"
#
# Each metric lives in a different Python environment on purpose - their torch
# pins are mutually unsatisfiable (t2v-eval 2.4.*, DOVER's requirements.txt
# claims ~1.13, VideoAlign needs 2.3.1 for the flash-attn wheel). Only the
# pyiqa panel shares t2v-eval's env, and it must: a separate env would drop the
# setuptools<81 pin that CLIP-IQA+ depends on.
#
# Metrics run SEQUENTIALLY, shards run in PARALLEL. Two metrics at once would
# just contend for the same GPUs.
set -u

VIDEO_ROOT=${1:?usage: run_extra_metrics.sh <video-root> <output-dir> [gpus] [metrics]}
OUT_DIR=${2:?usage: run_extra_metrics.sh <video-root> <output-dir> [gpus] [metrics]}
GPUS=${3:-0,1,2,3}
METRICS=${4:-"nriqa dover videoreward"}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T2V=${T2V_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
DOVER=${DOVER_ROOT:-$T2V/../DOVER}
VIDEOALIGN=${VIDEOALIGN_ROOT:-$T2V/../VideoAlign}

# Optional shell file containing HF_TOKEN, HF_HOME and proxy variables. A local
# `$T2V/.hfenv` is used automatically when present; it should remain gitignored.
if [ -n "${HF_ENV_FILE:-}" ]; then
    if [ ! -f "$HF_ENV_FILE" ]; then
        echo "ERROR: HF_ENV_FILE does not exist: $HF_ENV_FILE" >&2
        exit 1
    fi
    set -a; . "$HF_ENV_FILE"; set +a
elif [ -f "$T2V/.hfenv" ]; then
    set -a; . "$T2V/.hfenv"; set +a
fi

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NSHARDS=${#GPU_ARR[@]}
mkdir -p "$OUT_DIR" "$OUT_DIR/shards" "$OUT_DIR/logs"

# metric_common reads this to size every thread pool. Without it each shard can
# claim every host core for video decoding and starve the GPU workers.
export NUM_SHARDS="$NSHARDS"

echo "=================================================================="
echo "video root : $VIDEO_ROOT"
echo "output dir : $OUT_DIR"
echo "gpus       : $GPUS  (${NSHARDS} shards)"
echo "metrics    : $METRICS"
echo "t2v root   : $T2V"
echo "=================================================================="

require_exec() {
    if [ ! -x "$1" ]; then
        echo "ERROR: required executable not found: $1" >&2
        exit 1
    fi
}

merge_shards() {
    local name="$1"
    "$T2V/.venv/bin/python" - "$OUT_DIR" "$name" "$NSHARDS" <<'PY'
import glob
import sys
from pathlib import Path

import pandas as pd

out_dir, name, nshards = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
paths = sorted(glob.glob(str(out_dir / "shards" / f"{name}_shard*.csv")))
if len(paths) != nshards:
    print(f"WARNING: {name}: found {len(paths)} shard files, expected {nshards}")
if not paths:
    print(f"ERROR: {name}: no shards to merge")
    sys.exit(1)
df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df = df.sort_values(["group", "video_id"]).reset_index(drop=True)
merged = out_dir / f"{name}.csv"
df.to_csv(merged, index=False)

counts = df.groupby("group").size()
print(f"{name}: {len(df)} rows -> {merged}")
print(counts.to_string())
# A group short of the others means shards silently dropped videos.
if counts.nunique() != 1:
    print(f"WARNING: {name}: uneven per-group counts, some videos failed to score")
PY
}

run_sharded() {
    local name="$1"; shift
    echo ""
    echo "--- $name ---"
    local pids=()
    for i in "${!GPU_ARR[@]}"; do
        local gpu="${GPU_ARR[$i]}"
        local log="$OUT_DIR/logs/${name}_shard${i}.log"
        (
            CUDA_VISIBLE_DEVICES="$gpu" \
            "$@" \
                --video-root "$VIDEO_ROOT" \
                --output "$OUT_DIR/shards/${name}_shard${i}.csv" \
                --num-shards "$NSHARDS" --shard-index "$i" --force \
                > "$log" 2>&1
        ) &
        pids+=($!)
        echo "  shard $i -> GPU $gpu (pid ${pids[-1]}, log $log)"
    done

    local rc=0
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=1
    done
    if [ "$rc" -ne 0 ]; then
        echo "  !! at least one $name shard failed; see $OUT_DIR/logs/${name}_shard*.log"
    fi
    merge_shards "$name"
}

require_exec "$T2V/.venv/bin/python"
for metric in $METRICS; do
    case "$metric" in
        nriqa)
            run_sharded nriqa_panel \
                env PYTHONPATH="$T2V/scripts" "$T2V/.venv/bin/python" \
                "$T2V/scripts/run_nriqa_panel.py"
            ;;
        dover)
            require_exec "$DOVER/.venv/bin/python"
            run_sharded dover \
                env PYTHONPATH="$DOVER:$T2V/scripts" "$DOVER/.venv/bin/python" \
                "$T2V/scripts/run_dover.py" --dover-root "$DOVER"
            ;;
        videoreward)
            require_exec "$VIDEOALIGN/.venv/bin/python"
            run_sharded videoreward \
                env FORCE_QWENVL_VIDEO_READER=torchvision \
                PYTHONPATH="$VIDEOALIGN:$T2V/scripts" "$VIDEOALIGN/.venv/bin/python" \
                "$T2V/scripts/run_videoreward.py" --videoalign-root "$VIDEOALIGN"
            ;;
        *)
            echo "unknown metric: $metric (known: nriqa dover videoreward)"
            exit 1
            ;;
    esac
done

echo ""
echo "=================================================================="
echo "done. merged CSVs in $OUT_DIR"
ls -la "$OUT_DIR"/*.csv 2>/dev/null
