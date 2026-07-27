#!/usr/bin/env bash
# End-to-end G3 evaluation after the paired rCM videos have been transferred to
# this machine.
#
#   ./scripts/run_g3_rcm_eval.sh [video_root] [config] [output_dir] [gpus]
#
# The two endpoints stay separate all the way through:
#   - VBench subject_consistency (plus dynamic_degree as the freeze guard)
#   - explicit colour/exposure drift magnitudes from run_color_drift.py
#
# The final paired.csv contains both families but no composite score.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

VIDEO_ROOT=${1:-local/g3-rcm-30s}
CONFIG=${2:-configs/rcm-g3-30s.yaml}
OUT=${3:-outputs/g3-rcm-30s}
GPUS=${4:-0,1,2,3}
EXPECTED_PER_GROUP=${EXPECTED_PER_GROUP:-128}
COLOR_SHARDS=${COLOR_SHARDS:-4}
SKIP_VBENCH=${SKIP_VBENCH:-0}
PYTHON=${PYTHON:-.venv/bin/python}

[[ -x "$PYTHON" ]] || { echo "error: Python env not found: $PYTHON" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "error: config not found: $CONFIG" >&2; exit 1; }
"$PYTHON" -c 'import cv2' >/dev/null || { echo "error: OpenCV not available in $PYTHON" >&2; exit 1; }

GROUP_NAMES=(rcm-baseline rcm-pyramid)
mkdir -p "$OUT"

echo "=== 1/5 input integrity ==="
for group in "${GROUP_NAMES[@]}"; do
    dir="$VIDEO_ROOT/$group"
    [[ -d "$dir" ]] || { echo "error: missing group dir: $dir" >&2; exit 1; }
    n=$(find "$dir" -maxdepth 1 -name 'video_*.mp4' -size +0 | wc -l)
    [[ "$n" -eq "$EXPECTED_PER_GROUP" ]] || {
        echo "error: $group has $n/$EXPECTED_PER_GROUP non-empty videos" >&2
        exit 1
    }
    [[ -f "$dir/prompts.csv" ]] || { echo "error: missing $dir/prompts.csv" >&2; exit 1; }
    prompts=$($PYTHON -c 'import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))' "$dir/prompts.csv")
    [[ "$prompts" -eq "$EXPECTED_PER_GROUP" ]] || {
        echo "error: $group prompts.csv has $prompts/$EXPECTED_PER_GROUP rows" >&2
        exit 1
    }
done

# The first H200 sweep predated atomic .part.mp4 publishing. A SIGKILL could
# therefore leave a non-empty truncated MP4 that a size check calls complete.
# Open every file with the evaluation environment and require Wan's exact frame
# count before any metric sees it. OpenCV is used because the H200 has no ffprobe.
"$PYTHON" - "$VIDEO_ROOT" <<'PY'
import sys
from pathlib import Path

import cv2

root = Path(sys.argv[1])
bad = []
files = sorted(root.glob("*/video_*.mp4"))
for path in files:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else -1
    cap.release()
    if not opened or frames != 481:
        bad.append((str(path), frames))
if bad:
    for path, frames in bad:
        print(f"BAD_MP4 frames={frames} path={path}", file=sys.stderr)
    raise SystemExit(f"{len(bad)} invalid MP4 files")
print(f"validated {len(files)} MP4 files with OpenCV")
PY

echo "input complete: 2 x $EXPECTED_PER_GROUP videos, all 481 frames"

echo "=== 2/5 colour/exposure drift ($COLOR_SHARDS CPU shards) ==="
rm -f "$OUT"/color_drift_shard_*.csv
pids=()
for ((s=0; s<COLOR_SHARDS; s++)); do
    "$PYTHON" scripts/run_color_drift.py \
        --video-root "$VIDEO_ROOT" \
        --output "$OUT/color_drift_shard_${s}.csv" \
        --frame-stride 8 \
        --num-shards "$COLOR_SHARDS" --shard-index "$s" --force \
        > "$OUT/color_drift_shard_${s}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

"$PYTHON" - "$OUT" "$EXPECTED_PER_GROUP" <<'PY'
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
expected = int(sys.argv[2])
files = sorted(out.glob("color_drift_shard_*.csv"))
if not files:
    raise SystemExit("no colour-drift shard CSVs")
df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
if df.duplicated(["group", "video_id"]).any():
    raise SystemExit("duplicate (group, video_id) in colour-drift shards")
counts = df.groupby("group").size()
if set(counts.index) != {"rcm-baseline", "rcm-pyramid"} or not (counts == expected).all():
    raise SystemExit(f"colour-drift coverage mismatch:\n{counts}")
df.sort_values(["group", "video_id"]).to_csv(out / "color_drift.csv", index=False)
print(f"colour drift: {len(df)} rows\n{counts.to_string()}")
PY

if [[ "$SKIP_VBENCH" == "1" ]]; then
    echo "=== 3-4/5 VBench skipped (SKIP_VBENCH=1) ==="
    [[ ! -e "$OUT/vbench.csv" ]] || {
        echo "error: $OUT/vbench.csv already exists; use a clean output dir for color-only mode" >&2
        exit 1
    }
else
    echo "=== 3/5 VBench subject persistence + freeze guard ==="
    # The runner auto-launches one torchrun worker per visible GPU.
    CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" scripts/run_vbench.py \
        --config "$CONFIG" --force

    mapfile -t VBCSV < <(find "$OUT" -maxdepth 1 -name 'vbench_*.csv' ! -name 'vbench.csv' -print)
    [[ ${#VBCSV[@]} -eq 1 ]] || {
        printf 'error: expected exactly one raw VBench CSV, found %s:\n%s\n' \
            "${#VBCSV[@]}" "${VBCSV[*]}" >&2
        exit 1
    }

    echo "=== 4/5 restore paired IDs and check coverage ==="
    "$PYTHON" scripts/vbench_to_paired_csv.py \
        --runner-csv "${VBCSV[0]}" \
        --dims subject_consistency background_consistency dynamic_degree imaging_quality \
        --out "$OUT/vbench.csv"

    "$PYTHON" - "$OUT/vbench.csv" "$EXPECTED_PER_GROUP" <<'PY'
import sys
import pandas as pd

path, expected = sys.argv[1], int(sys.argv[2])
df = pd.read_csv(path)
counts = df.groupby("group").size()
if set(counts.index) != {"rcm-baseline", "rcm-pyramid"} or not (counts == expected).all():
    raise SystemExit(f"VBench coverage mismatch:\n{counts}")
print(f"VBench: {len(df)} rows\n{counts.to_string()}")
PY
fi

echo "=== 5/5 paired statistics (no composite) ==="
"$PYTHON" scripts/compare_groups.py \
    --results "$OUT" \
    --baseline rcm-baseline --treatment rcm-pyramid \
    --out "$OUT/paired.csv" | tee "$OUT/paired.txt"

echo "=== G3 EVALUATION DONE ==="
