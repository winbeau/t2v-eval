#!/usr/bin/env python3
"""
metric_common.py
Shared plumbing for the non-VBench metric runners (run_nriqa_panel.py,
run_dover.py, run_videoreward.py).

These runners deliberately do NOT go through preprocess_videos.py: they score
the files under --video-root directly. Do not infer what frames a separate
VBench run used merely because the repository supports a preprocessed cache.
For same-frame corroboration, point both evaluations at an explicitly verified
common input set and record its resolution, frame rate, and codec.

The expected tree is what scripts/fetch_main_table.py produces:

    <video_root>/<group>/prompts.csv        # index,prompt  (index zero-padded)
    <video_root>/<group>/video_000.mp4 ...
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def _cap_threads() -> int:
    """Cap per-process thread pools before numpy/torch/cv2 are imported.

    These runners are CPU-bound on video decoding, not GPU-bound. Left alone,
    every library sizes its pool to the full core count, so N shards on a
    96-core box spawn ~190 threads each - 760 threads fighting over 96 cores,
    load average ~150, and all four GPUs sitting at 0% while the CPUs thrash.
    Measured effect on DOVER: 2.75 s/video alone versus ~16 s/video with four
    unconstrained shards.

    METRIC_THREADS overrides; otherwise split the cores evenly across shards
    (NUM_SHARDS is exported by run_extra_metrics.sh).
    """
    explicit = os.environ.get("METRIC_THREADS")
    if explicit:
        n = max(1, int(explicit))
    else:
        cores = os.cpu_count() or 8
        shards = max(1, int(os.environ.get("NUM_SHARDS", "1")))
        n = max(1, cores // shards)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, str(n))
    return n


THREADS = _cap_threads()

import pandas as pd  # noqa: E402


def apply_torch_thread_cap() -> None:
    """Call once after torch is imported, from each runner's main()."""
    try:
        import torch

        torch.set_num_threads(THREADS)
    except Exception:
        pass
    try:
        import cv2

        cv2.setNumThreads(min(THREADS, 4))
    except Exception:
        pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def discover_videos(
    video_root: Path,
    groups: list[str] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Walk <video_root>/<group>/video_*.mp4 into a flat frame.

    Returns columns: video_id, group, prompt, video_path.
    `video_id` is the bare stem (`video_000`), unique only within a group, so
    always join on (group, video_id).
    """
    video_root = Path(video_root)
    if not video_root.is_dir():
        raise SystemExit(f"video root does not exist: {video_root}")

    group_dirs = sorted(d for d in video_root.iterdir() if d.is_dir())
    if groups:
        wanted = set(groups)
        missing = wanted - {d.name for d in group_dirs}
        if missing:
            raise SystemExit(
                f"groups not found under {video_root}: {sorted(missing)}\n"
                f"available: {[d.name for d in group_dirs]}"
            )
        group_dirs = [d for d in group_dirs if d.name in wanted]

    rows: list[dict] = []
    for gdir in group_dirs:
        prompts: dict[str, str] = {}
        pcsv = gdir / "prompts.csv"
        if pcsv.exists():
            pdf = pd.read_csv(pcsv, dtype={"index": str})
            if "index" in pdf.columns and "prompt" in pdf.columns:
                # index is zero-padded ("000") and pairs with video_000.mp4.
                prompts = {
                    str(i).strip(): str(p) for i, p in zip(pdf["index"], pdf["prompt"], strict=True)
                }
        else:
            logger.warning("no prompts.csv in %s - prompt column will be empty", gdir)

        videos = sorted(gdir.glob("video_*.mp4"))
        if limit:
            videos = videos[:limit]
        for vp in videos:
            idx = vp.stem.split("_")[-1]
            rows.append(
                {
                    "video_id": vp.stem,
                    "group": gdir.name,
                    "prompt": prompts.get(idx, prompts.get(str(int(idx)), "")),
                    "video_path": str(vp),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no video_*.mp4 found under {video_root}")

    missing_prompt = int((df["prompt"] == "").sum())
    if missing_prompt:
        logger.warning("%d/%d videos have no prompt text", missing_prompt, len(df))
    logger.info(
        "discovered %d videos across %d groups: %s",
        len(df),
        df["group"].nunique(),
        sorted(df["group"].unique()),
    )
    return df


def shard(df: pd.DataFrame, num_shards: int, shard_index: int) -> pd.DataFrame:
    """Round-robin slice, so every shard sees a similar mix of groups."""
    if num_shards <= 1:
        return df
    if not 0 <= shard_index < num_shards:
        raise SystemExit(f"shard_index {shard_index} out of range for {num_shards} shards")
    out = df.iloc[shard_index::num_shards].reset_index(drop=True)
    logger.info("shard %d/%d -> %d videos", shard_index, num_shards, len(out))
    return out


def write_results(df: pd.DataFrame, out_path: Path, score_cols: list[str]) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("wrote %d rows -> %s", len(df), out_path)

    present = [c for c in score_cols if c in df.columns]
    if not present or df.empty:
        return
    summary = df.groupby("group")[present].agg(["mean", "std"])
    logger.info("\n%s", summary.to_string())


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--video-root",
        required=True,
        help="directory of <group>/video_*.mp4, e.g. local/main-table-30s",
    )
    parser.add_argument("--output", required=True, help="output CSV path")
    parser.add_argument("--groups", nargs="*", default=None, help="subset of group names")
    parser.add_argument(
        "--limit", type=int, default=None, help="first N videos per group (smoke test)"
    )
    parser.add_argument("--device", default="cuda", help="torch device")
    parser.add_argument("--num-shards", type=int, default=1, help="split work across processes")
    parser.add_argument(
        "--shard-index", type=int, default=0, help="which shard this process handles"
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing output CSV")


def guard_existing(out_path: Path, force: bool) -> None:
    if Path(out_path).exists() and not force:
        logger.info("output already exists: %s (use --force to recompute)", out_path)
        sys.exit(0)


def frame_windows(n_frames: int, win: int) -> list[tuple[int, int]]:
    """Non-overlapping [start, end) windows covering n_frames.

    A trailing remainder shorter than half a window is merged into the previous
    one rather than scored as its own short clip.
    """
    if n_frames <= win:
        return [(0, n_frames)]
    bounds = [(s, min(s + win, n_frames)) for s in range(0, n_frames, win)]
    if len(bounds) >= 2 and (bounds[-1][1] - bounds[-1][0]) < win // 2:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    return bounds


def quintile_trend(values: list[float]) -> tuple[float, float, float]:
    """(first-quintile mean, last-quintile mean, last - first).

    The delta is the long-video payload: it exposes drift across a 30-60 s clip
    that a single clip-level mean hides.
    """
    import numpy as np

    arr = np.asarray([v for v in values if v == v], dtype=float)  # drop NaN
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    k = max(1, arr.size // 5)
    first = float(arr[:k].mean())
    last = float(arr[-k:].mean())
    return first, last, last - first
