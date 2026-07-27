"""Tests for the current-runner input mode of vbench_to_paired_csv.py."""

import pandas as pd
import pytest

from scripts.vbench_to_paired_csv import load_runner_csv


def test_runner_csv_restores_paired_video_ids(tmp_path):
    path = tmp_path / "vbench.csv"
    pd.DataFrame(
        [
            {"video_id": "g1_video_000", "group": "baseline", "subject_consistency": 0.8},
            {"video_id": "g1_video_001", "group": "baseline", "subject_consistency": 0.7},
            {"video_id": "g2_video_000", "group": "pyramid", "subject_consistency": 0.9},
            {"video_id": "g2_video_001", "group": "pyramid", "subject_consistency": 0.85},
        ]
    ).to_csv(path, index=False)

    out = load_runner_csv(path, ["subject_consistency"])
    assert out.columns.tolist() == ["video_id", "group", "subject_consistency"]
    assert set(out.video_id) == {"video_000", "video_001"}
    assert out.groupby("group").size().to_dict() == {"baseline": 2, "pyramid": 2}


def test_runner_csv_does_not_strip_real_group_names(tmp_path):
    """Only VBench's leading gN_ alias is synthetic."""
    path = tmp_path / "vbench.csv"
    pd.DataFrame(
        [
            {"video_id": "my_g1_video_000", "group": "baseline", "score": 1.0},
            {"video_id": "my_g2_video_000", "group": "pyramid", "score": 2.0},
        ]
    ).to_csv(path, index=False)

    out = load_runner_csv(path, ["score"])
    assert out.video_id.tolist() == ["my_g1_video_000", "my_g2_video_000"]


def test_runner_csv_rejects_uneven_coverage(tmp_path):
    path = tmp_path / "vbench.csv"
    pd.DataFrame(
        [
            {"video_id": "g1_video_000", "group": "baseline", "score": 1.0},
            {"video_id": "g1_video_001", "group": "baseline", "score": 1.0},
            {"video_id": "g2_video_000", "group": "pyramid", "score": 2.0},
        ]
    ).to_csv(path, index=False)

    with pytest.raises(SystemExit, match="uneven per-group coverage"):
        load_runner_csv(path, ["score"])


def test_runner_csv_rejects_duplicate_after_prefix_removal(tmp_path):
    path = tmp_path / "vbench.csv"
    pd.DataFrame(
        [
            {"video_id": "g1_video_000", "group": "baseline", "score": 1.0},
            {"video_id": "video_000", "group": "baseline", "score": 1.1},
        ]
    ).to_csv(path, index=False)

    with pytest.raises(SystemExit, match=r"duplicate \(group, video_id\)"):
        load_runner_csv(path, ["score"])


def test_runner_csv_rejects_missing_requested_dimension(tmp_path):
    path = tmp_path / "vbench.csv"
    pd.DataFrame([{"video_id": "g1_video_000", "group": "baseline", "score": 1.0}]).to_csv(
        path, index=False
    )

    with pytest.raises(SystemExit, match="requested dimensions not found"):
        load_runner_csv(path, ["subject_consistency"])
