"""CPU-only tests for the extra-metric comparison and VBench conversion tools."""

import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from compare_groups import holm, paired  # noqa: E402
from vbench_to_paired_csv import resolve_scale, video_id_of  # noqa: E402


def test_holm_step_down_preserves_input_order():
    adjusted = holm([0.04, 0.001, 0.02])

    assert adjusted == pytest.approx([0.04, 0.003, 0.04])


def test_paired_uses_shared_video_ids_and_reports_higher_is_better():
    df = pd.DataFrame(
        {
            "group": ["base"] * 4 + ["treatment"] * 4,
            "video_id": ["video_000", "video_001", "video_002", "video_003"] * 2,
            "maniqa": [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        }
    )

    result = paired(df, ["maniqa"], "base", "treatment").iloc[0]

    assert result["direction"] == "higher"
    assert result["n"] == 4
    assert result["baseline"] == pytest.approx(0.25)
    assert result["treatment"] == pytest.approx(0.35)
    assert result["mean_diff"] == pytest.approx(0.1)
    assert result["win_rate"] == 1.0
    assert result["p_holm"] == result["p_wilcoxon"]


def test_vbench_video_id_and_scale_are_derived_from_runner_output():
    assert video_id_of("split_clip/video_007/video_007_003.mp4") == "video_007"
    by_video = {"video_000": [50.0, 70.0], "video_001": [40.0, 80.0]}

    assert resolve_scale("imaging_quality", 0.6, by_video) == pytest.approx(0.01)
