"""Direction handling for paired rebuttal tables."""

import numpy as np
import pandas as pd

from scripts.compare_groups import paired


def _two_group(values):
    rows = []
    for group, group_values in values.items():
        for i, record in enumerate(group_values):
            rows.append({"group": group, "video_id": f"video_{i:03d}", **record})
    return pd.DataFrame(rows)


def test_paired_win_rate_respects_metric_direction():
    df = _two_group(
        {
            "base": [
                {"subject_consistency": 0.5, "deltae_final": 20.0, "sat_drift": 0.1},
                {"subject_consistency": 0.6, "deltae_final": 10.0, "sat_drift": -0.1},
            ],
            "pyramid": [
                {"subject_consistency": 0.7, "deltae_final": 15.0, "sat_drift": 0.2},
                {"subject_consistency": 0.5, "deltae_final": 8.0, "sat_drift": -0.2},
            ],
        }
    )
    out = paired(
        df,
        ["subject_consistency", "deltae_final", "sat_drift"],
        "base",
        "pyramid",
    ).set_index("metric")

    # Higher subject consistency wins on prompt 0 only.
    assert out.loc["subject_consistency", "direction"] == "higher"
    assert out.loc["subject_consistency", "win_rate"] == 0.5

    # Lower DeltaE wins on both prompts.
    assert out.loc["deltae_final", "direction"] == "lower"
    assert out.loc["deltae_final", "win_rate"] == 1.0

    # Signed drift says which way the palette moved; +/- is not better/worse.
    assert out.loc["sat_drift", "direction"] == "signed"
    assert np.isnan(out.loc["sat_drift", "win_rate"])
