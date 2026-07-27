#!/usr/bin/env python3
"""Turn VBench's per-clip results into the per-video CSV `compare_groups.py` eats.

VBench reports one aggregate number per group, while the clip-level scores are
available in `<group>/vbench_results/<dim>_eval_results.json`. This converter
surfaces per-video values so the paired statistics already built for DOVER and
the NR-IQA panel apply unchanged -- they merge on `(group, video_id)` and do
not care which metric produced the column.

Do not automatically call the result an error bar for a printed paper table.
In the motivating benchmark, three 30s Self-arm rows were aggregated over only
the first 32 prompts, and the published 30s Pyramid videos came from a different
proxy run. The converted 128-prompt data are a valid paired protocol in their
own right, but their provenance must be reported separately.

Output columns match `dover.csv` / `nriqa_panel.csv`: `video_id`, `group`, then
one column per dimension.

Usage:
    # Older layout: one VBench results directory per group.
    python scripts/vbench_to_paired_csv.py \
        --group causal-forcing-30s:causal-forcing-30s/vbench_results \
        --group causal-forcing-pyramid-30s:causal-forcing-pyramid-30s/vbench_results \
        --out outputs/main-table-30s/vbench.csv

    # Current runner: one already-per-video CSV containing every group. Duplicate
    # video IDs are prefixed as g1_video_000 / g2_video_000 during evaluation;
    # this mode removes only that runner-added prefix so the two arms pair again.
    python scripts/vbench_to_paired_csv.py \
        --runner-csv outputs/g3/vbench_g3.csv \
        --out outputs/g3/vbench.csv
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

# VBench keeps some dimensions in their native units and normalises only at the
# aggregate. imaging_quality is the one that bites: per-clip values are raw MUSIQ
# in [0, 100] while the reported group score is the /100 version. Rather than
# hardcode a table that silently rots, each dimension's scale is *derived* by
# checking which candidate reproduces the aggregate the runner already wrote.
CANDIDATE_SCALES = (1.0, 1.0 / 100.0)
SCALE_TOL = 1e-6

CLIP_RE = re.compile(r"(video_\d+)[/_]")
RUNNER_GROUP_PREFIX_RE = re.compile(r"^g\d+_")


def video_id_of(clip_path: str) -> str:
    """`.../split_clip/video_007/video_007_003.mp4` -> `video_007`."""
    m = CLIP_RE.search(Path(clip_path).name) or CLIP_RE.search(clip_path)
    if not m:
        raise ValueError(f"cannot recover a video id from {clip_path!r}")
    return m.group(1)


def load_dimension(path: Path) -> tuple[str, float, dict[str, list[float]]]:
    """Return (dimension, reported aggregate, per-video list of clip scores)."""
    payload = json.loads(path.read_text())
    if len(payload) != 1:
        raise ValueError(f"{path}: expected exactly one dimension, got {list(payload)}")
    dim, body = next(iter(payload.items()))
    aggregate = float(body[0])

    # body[1] and body[2] hold the same clip scores; body[2]'s paths carry an
    # extra "/video.mp4" suffix. Take the first and ignore the duplicate.
    per_clip = body[1]
    by_video: dict[str, list[float]] = defaultdict(list)
    for row in per_clip:
        by_video[video_id_of(row["video_path"])].append(float(row["video_results"]))
    return dim, aggregate, dict(by_video)


def resolve_scale(dim: str, aggregate: float, by_video: dict[str, list[float]]) -> float:
    """Pick the scale that reproduces the runner's own aggregate.

    This doubles as the correctness check on the whole conversion: if no scale
    reproduces the number VBench reported, the clip grouping is wrong and the
    per-prompt column would be quietly meaningless.
    """
    flat = [v for vals in by_video.values() for v in vals]
    raw_mean = sum(flat) / len(flat)
    for scale in CANDIDATE_SCALES:
        if abs(raw_mean * scale - aggregate) <= max(SCALE_TOL, abs(aggregate) * 1e-6):
            return scale
    raise SystemExit(
        f"{dim}: mean of {len(flat)} clip scores is {raw_mean:.6f}, which matches "
        f"neither {aggregate:.6f} nor {aggregate * 100:.6f}. The clip grouping or the "
        f"results file is not what this script assumes; refusing to emit a column."
    )


def load_runner_csv(path: Path, dims: list[str] | None) -> pd.DataFrame:
    """Normalise the current runner's already-per-video, multi-group CSV.

    When two groups both contain `video_000.mp4`, the runner makes the IDs unique
    for VBench as `g1_video_000` and `g2_video_000`. That is necessary inside one
    VBench invocation but destroys the join key for a paired comparison. Remove
    only this generated prefix; never infer pairing from row order.
    """
    df = pd.read_csv(path)
    required = {"group", "video_id"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing required columns {sorted(missing)}")

    df["video_id"] = df["video_id"].astype(str).str.replace(RUNNER_GROUP_PREFIX_RE, "", regex=True)
    if dims:
        missing_dims = set(dims) - set(df.columns)
        if missing_dims:
            raise SystemExit(f"{path}: requested dimensions not found: {sorted(missing_dims)}")
        df = df[["video_id", "group", *dims]]

    duplicate = df.duplicated(["group", "video_id"], keep=False)
    if duplicate.any():
        bad = df.loc[duplicate, ["group", "video_id"]].head(10)
        raise SystemExit(
            f"{path}: duplicate (group, video_id) after prefix removal:\n"
            f"{bad.to_string(index=False)}"
        )

    counts = df.groupby("group").size()
    if counts.nunique() != 1:
        raise SystemExit(
            f"{path}: uneven per-group coverage after normalisation:\n{counts.to_string()}"
        )
    return df.sort_values(["group", "video_id"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--group",
        action="append",
        metavar="NAME:DIR",
        help="group label and its vbench_results directory; repeatable",
    )
    source.add_argument(
        "--runner-csv",
        type=Path,
        help="current runner's per-video CSV containing all groups",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--dims",
        nargs="*",
        default=None,
        help="restrict to these dimensions (default: every available dimension)",
    )
    args = ap.parse_args()

    if args.runner_csv:
        merged = load_runner_csv(args.runner_csv, args.dims)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(args.out, index=False)
        print(f"{len(merged)} rows x {merged.shape[1] - 2} dimensions -> {args.out}")
        print(merged.groupby("group").size().to_string())
        return

    frames = []
    for spec in args.group:
        if ":" not in spec:
            raise SystemExit(f"--group expects NAME:DIR, got {spec!r}")
        name, _, dirname = spec.partition(":")
        results_dir = Path(dirname)
        files = sorted(results_dir.glob("*_eval_results.json"))
        if args.dims:
            files = [f for f in files if f.name.replace("_eval_results.json", "") in args.dims]
        if not files:
            raise SystemExit(f"{results_dir}: no matching *_eval_results.json")

        columns: dict[str, dict[str, float]] = {}
        n_clips = None
        for path in files:
            dim, aggregate, by_video = load_dimension(path)
            scale = resolve_scale(dim, aggregate, by_video)
            counts = {len(v) for v in by_video.values()}
            if len(counts) != 1:
                print(
                    f"  !! {name}/{dim}: uneven clips per video {sorted(counts)}; "
                    f"per-video means still computed, but the group mean is clip-weighted"
                )
            n_clips = n_clips or sum(len(v) for v in by_video.values())
            columns[dim] = {vid: sum(vals) * scale / len(vals) for vid, vals in by_video.items()}
            note = "" if scale == 1.0 else f" (x{scale:g})"
            print(
                f"  {name:32s} {dim:20s} agg={aggregate:.6f} "
                f"videos={len(by_video)} clips/video={counts.pop() if counts else '?'}{note}"
            )

        df = pd.DataFrame(columns)
        df.index.name = "video_id"
        df = df.reset_index()
        df.insert(1, "group", name)
        frames.append(df.sort_values("video_id"))

    merged = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"\n{len(merged)} rows x {merged.shape[1] - 2} dimensions -> {args.out}")
    print(merged.groupby("group").size().to_string())


if __name__ == "__main__":
    main()
