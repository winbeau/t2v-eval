"""
Tests for scripts/run_color_drift.py — colour/exposure drift metric.

The metric's whole purpose is to be sensitive to the failure mode
`temporal_flickering` and `imaging_quality` are blind to (slow, monotone
palette drift), so the tests are built around synthetic clips whose drift is
known in closed form.
"""

import numpy as np
import pytest

from scripts.run_color_drift import SCORE_COLS, _srgb_to_lab, color_drift

H, W, N = 8, 8, 40


def _const(rgb, n=N):
    """A clip that never changes."""
    f = np.zeros((n, H, W, 3), dtype=np.uint8)
    f[:] = np.array(rgb, dtype=np.uint8)
    return f


def _ramp(rgb_start, rgb_end, n=N):
    """A clip that walks linearly from one flat colour to another."""
    t = np.linspace(0, 1, n)[:, None]
    cols = (np.array(rgb_start) * (1 - t) + np.array(rgb_end) * t).round().astype(np.uint8)
    return np.broadcast_to(cols[:, None, None, :], (n, H, W, 3)).copy()


def test_static_clip_has_zero_drift():
    d = color_drift(_const((120, 90, 60)))
    for col in SCORE_COLS:
        assert abs(d[col]) < 1e-6, f"{col} nonzero on a static clip: {d[col]}"


def test_oversaturation_is_positive_sat_drift():
    """The observed rCM failure mode: colours push outward over the clip."""
    d = color_drift(_ramp((128, 118, 108), (255, 60, 0)))
    assert d["sat_drift"] > 0.3
    assert d["sat_drift_abs"] == pytest.approx(d["sat_drift"])
    assert d["deltae_final"] > 20


def test_desaturation_is_negative_sat_drift():
    """Keep the sign for diagnosis and a separate lower-is-better magnitude."""
    d = color_drift(_ramp((255, 60, 0), (128, 118, 108)))
    assert d["sat_drift"] < -0.3
    assert d["sat_drift_abs"] == pytest.approx(-d["sat_drift"])


def test_exposure_walk_shows_in_lum_not_sat():
    """A grey clip that brightens has no hue and (almost) no saturation change."""
    d = color_drift(_ramp((40, 40, 40), (210, 210, 210)))
    assert d["lum_drift"] > 0.5
    assert d["lum_drift_abs"] == pytest.approx(d["lum_drift"])
    assert abs(d["sat_drift"]) < 1e-6


def test_slow_drift_is_invisible_to_adjacent_frame_differences():
    """The reason this metric exists.

    Over 40 frames a full red->cyan walk moves ~5/255 per frame -- a flicker
    metric (mean abs adjacent-frame delta) sees essentially nothing, while the
    end-to-end palette shift is enormous. If this assertion ever fails, the
    argument for keeping this file separate from temporal_flickering is gone.
    """
    frames = _ramp((220, 40, 40), (40, 220, 220))
    adjacent = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean()
    assert adjacent < 6.0, f"per-frame delta {adjacent} is not 'slow'"
    assert color_drift(frames)["deltae_final"] > 40


def test_hue_drift_wraps_correctly():
    """Circular mean: a hue crossing the 0/360 seam must not report ~360 deg."""
    # Red (0 deg) -> magenta (300 deg) is a -60 deg move the short way round.
    d = color_drift(_ramp((220, 30, 30), (220, 30, 220)))
    assert abs(d["hue_drift"]) <= 180.0
    assert 20 < d["hue_drift_abs"] < 90, d["hue_drift_abs"]


def test_hue_ignores_near_grey_pixels():
    """Hue is numerically unstable near grey, so it is saturation-weighted.

    Half the frame is a stable saturated red, half is grey noise whose hue is
    arbitrary. The reported drift must follow the red, not the noise.
    """
    rng = np.random.default_rng(0)
    frames = np.zeros((N, H, W, 3), dtype=np.uint8)
    frames[:, :, : W // 2] = np.array([220, 30, 30], dtype=np.uint8)
    grey = rng.integers(126, 130, size=(N, H, W // 2, 1))
    frames[:, :, W // 2 :] = np.repeat(grey, 3, axis=-1).astype(np.uint8)
    assert color_drift(frames)["hue_drift_abs"] < 5.0


def test_hue_is_nan_without_a_chromatic_reference():
    """Do not manufacture a hue direction from a grey opening quintile."""
    frames = np.concatenate([_const((128, 128, 128), 8), _const((220, 30, 30), 32)])
    assert np.isnan(color_drift(frames)["hue_drift"])


def test_hue_is_nan_without_a_chromatic_final_quintile():
    """A grey ending has no hue direction either, even after a chromatic start."""
    frames = np.concatenate([_const((220, 30, 30), 32), _const((128, 128, 128), 8)])
    drift = color_drift(frames)
    assert np.isnan(drift["hue_drift"])
    assert drift["hue_last_resultant"] <= 1e-6


def test_auc_separates_early_drift_from_late_drift():
    """Two clips, same endpoint, different timing -- deltae_final cannot tell
    them apart and deltae_auc must.

    Both clips need a flat first quintile (8 of 40 frames): the reference is
    that quintile, so a clip whose ramp starts at frame 0 is measured against
    its own mid-ramp average rather than against its starting colour.
    """
    dark, bright = (30, 30, 30), (230, 230, 230)
    ramp = _ramp(dark, bright, 8)
    early = np.concatenate([_const(dark, 8), ramp, _const(bright, 24)])
    late = np.concatenate([_const(dark, 24), ramp, _const(bright, 8)])
    de, dl = color_drift(early), color_drift(late)
    assert de["deltae_final"] == pytest.approx(dl["deltae_final"], rel=0.05)
    assert de["deltae_auc"] > dl["deltae_auc"] * 1.8


def test_short_clip_returns_nan_not_garbage():
    d = color_drift(_const((100, 100, 100), n=3))
    assert all(np.isnan(d[c]) for c in SCORE_COLS)


def test_lab_conversion_matches_known_values():
    """Guard the hand-rolled sRGB->Lab against reference values (CIE, D65)."""
    lab = _srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]]))
    np.testing.assert_allclose(lab[0], [100.0, 0.0, 0.0], atol=0.02)
    np.testing.assert_allclose(lab[1], [0.0, 0.0, 0.0], atol=0.02)
    np.testing.assert_allclose(lab[2], [53.24, 80.09, 67.20], atol=0.05)
