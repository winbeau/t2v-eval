#!/usr/bin/env python3
"""Aggregate first-N VBench per-video rows into group summary CSVs."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize import cleanup_summary_column_names, compute_group_summary

logger = logging.getLogger(__name__)

VIDEO_ID_PATTERN = re.compile(r"video_(\d+)$")
NON_METRIC_COLUMNS = {
    "video_id",
    "group",
    "prompt",
    "video_path",
}
TEMP_COLUMNS = {"__video_index"}


def parse_video_index(video_id: object) -> int:
    """Extract the numeric suffix from IDs like g1_video_031."""
    match = VIDEO_ID_PATTERN.search(str(video_id))
    if match is None:
        raise ValueError(f"video_id does not end with video_###: {video_id!r}")
    return int(match.group(1))


def select_first_n_by_video_id(
    df: pd.DataFrame,
    first_n: int,
    *,
    group_col: str = "group",
    video_id_col: str = "video_id",
) -> pd.DataFrame:
    """Select the first N rows per group after sorting by numeric video_id suffix."""
    if first_n <= 0:
        raise ValueError(f"first_n must be positive, got {first_n}")

    missing = {group_col, video_id_col} - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    work_df = df.copy()
    work_df["__video_index"] = work_df[video_id_col].map(parse_video_index)

    duplicate_mask = work_df.duplicated(subset=[group_col, "__video_index"], keep=False)
    if duplicate_mask.any():
        examples = (
            work_df.loc[duplicate_mask, [group_col, video_id_col]]
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(f"Duplicate video indices within group make first-N ambiguous: {examples}")

    counts = work_df.groupby(group_col, dropna=False).size()
    short_counts = counts[counts < first_n]
    if not short_counts.empty:
        details = ", ".join(
            f"{group!r} has {count} rows, need {first_n}" for group, count in short_counts.items()
        )
        raise ValueError(f"Cannot select first {first_n} videos per group: {details}")

    ordered_df = work_df.sort_values([group_col, "__video_index"], kind="mergesort")
    selected_df = ordered_df.groupby(group_col, sort=True, group_keys=False).head(first_n)
    return selected_df.drop(columns=["__video_index"]).reset_index(drop=True)


def get_numeric_metric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric columns that should be aggregated as metrics."""
    excluded = NON_METRIC_COLUMNS.union(TEMP_COLUMNS)
    return [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def aggregate_first_n_by_group(df: pd.DataFrame, first_n: int) -> pd.DataFrame:
    """Aggregate numeric metric columns for the first N videos in each group."""
    selected_df = select_first_n_by_video_id(df, first_n=first_n)
    metric_cols = get_numeric_metric_columns(selected_df)
    if not metric_cols:
        raise ValueError("No numeric metric columns found to aggregate.")

    summary_df = compute_group_summary(selected_df, metric_cols)
    summary_df = cleanup_summary_column_names(summary_df)
    return summary_df.sort_values("group").reset_index(drop=True)


def build_output_path(input_path: Path, output_dir: Path, first_n: int, prefix: str) -> Path:
    return output_dir / f"{prefix}{input_path.stem}_first{first_n}.csv"


def update_frontend_manifest(frontend_data_dir: Path, file_name: str) -> None:
    manifest_path = frontend_data_dir / "manifest.json"
    existing_files: set[str] = set()
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_files = set(manifest.get("files", []))
        except (json.JSONDecodeError, AttributeError, TypeError):
            existing_files = set()

    discovered_csv_files = {p.name for p in frontend_data_dir.glob("*.csv") if p.is_file()}
    files = sorted(existing_files.union(discovered_csv_files).union({file_name}))
    manifest_path.write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")


def copy_to_frontend(output_path: Path, frontend_data_dir: Path) -> Path:
    frontend_data_dir.mkdir(parents=True, exist_ok=True)
    copied_path = frontend_data_dir / output_path.name
    shutil.copy2(output_path, copied_path)
    update_frontend_manifest(frontend_data_dir, output_path.name)
    return copied_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate numeric VBench metrics from the first N videos per group."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input per-video VBench CSV.")
    parser.add_argument("--first-n", required=True, type=int, help="Number of videos per group.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for output CSV.")
    parser.add_argument(
        "--prefix",
        default="",
        help="Output filename prefix before the input CSV stem.",
    )
    parser.add_argument(
        "--copy-to-frontend",
        action="store_true",
        help="Copy output CSV to frontend/public/data and update manifest.json.",
    )
    parser.add_argument(
        "--frontend-data-dir",
        default=PROJECT_ROOT / "frontend" / "public" / "data",
        type=Path,
        help="Frontend data directory used with --copy-to-frontend.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    input_path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    summary_df = aggregate_first_n_by_group(df, first_n=args.first_n)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = build_output_path(input_path, args.output_dir, args.first_n, args.prefix)
    summary_df.to_csv(output_path, index=False)
    logger.info("Wrote aggregate summary: %s", output_path)

    if args.copy_to_frontend:
        copied_path = copy_to_frontend(output_path, args.frontend_data_dir)
        logger.info("Copied aggregate summary to frontend: %s", copied_path)

    logger.info("Aggregated %d groups with n_videos=%d", len(summary_df), args.first_n)


if __name__ == "__main__":
    main()
