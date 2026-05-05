import pandas as pd
import pytest

from scripts.aggregate_vbench_first_n import (
    aggregate_first_n_by_group,
    get_numeric_metric_columns,
    select_first_n_by_video_id,
)


def _rows(group: str, prefix: str, count: int) -> list[dict]:
    return [
        {
            "video_id": f"{prefix}_video_{i:03d}",
            "group": group,
            "prompt": f"prompt {i}",
            "video_path": f"/videos/{prefix}_{i:03d}.mp4",
            "metric_value": float(i),
            "quality": float(i * 2),
        }
        for i in range(count)
    ]


def test_sorts_video_ids_by_numeric_suffix_before_selecting():
    df = pd.DataFrame(
        [
            {
                "video_id": "g1_video_010",
                "group": "g1",
                "metric_value": 10.0,
            },
            {
                "video_id": "g1_video_002",
                "group": "g1",
                "metric_value": 2.0,
            },
            {
                "video_id": "g1_video_001",
                "group": "g1",
                "metric_value": 1.0,
            },
            {
                "video_id": "g1_video_000",
                "group": "g1",
                "metric_value": 0.0,
            },
        ]
    )

    selected = select_first_n_by_video_id(df, first_n=3)

    assert selected["video_id"].tolist() == [
        "g1_video_000",
        "g1_video_001",
        "g1_video_002",
    ]


def test_selects_exactly_first_32_rows_per_group():
    df = pd.DataFrame(_rows("g1", "g1", 40) + _rows("g2", "g2", 40))

    selected = select_first_n_by_video_id(df, first_n=32)

    assert selected.groupby("group").size().to_dict() == {"g1": 32, "g2": 32}
    assert selected.groupby("group")["metric_value"].max().to_dict() == {"g1": 31.0, "g2": 31.0}


def test_group_with_fewer_than_first_n_rows_fails_clearly():
    df = pd.DataFrame(_rows("g1", "g1", 32) + _rows("short", "g2", 31))

    with pytest.raises(ValueError, match="short.*31.*32"):
        select_first_n_by_video_id(df, first_n=32)


def test_non_metric_columns_are_excluded_from_aggregation():
    df = pd.DataFrame(_rows("g1", "g1", 32))
    df["prompt"] = range(32)

    metric_cols = get_numeric_metric_columns(df)
    summary = aggregate_first_n_by_group(df, first_n=32)

    assert metric_cols == ["metric_value", "quality"]
    assert "video_id_mean" not in summary.columns
    assert "group_mean" not in summary.columns
    assert "prompt_mean" not in summary.columns
    assert "video_path_mean" not in summary.columns


def test_summary_has_frontend_compatible_columns():
    df = pd.DataFrame(_rows("g1", "g1", 32))

    summary = aggregate_first_n_by_group(df, first_n=32)

    assert list(summary.columns) == [
        "group",
        "n_videos",
        "metric_value_mean",
        "metric_value_std",
        "quality_mean",
        "quality_std",
    ]
    assert summary.loc[0, "group"] == "g1"
    assert summary.loc[0, "n_videos"] == 32
    assert summary.loc[0, "metric_value_mean"] == 15.5
