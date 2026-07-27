#!/usr/bin/env python3
"""
run_color_drift.py
Colour and exposure drift across a long clip, measured against the clip's own
opening -- CPU-only, no learned model.

WHY THIS EXISTS
---------------
Visual inspection of the rCM arms showed two failure modes that move
independently: the subject dissolves, and the palette drifts (oversaturation,
sky turning cyan). VBench's `subject_consistency` and `background_consistency`
track the first. Nothing in this repo tracks the second:

  - `imaging_quality` (MUSIQ) is a per-frame blind IQA score. A uniformly
    oversaturated frame is not a distorted frame, and MUSIQ happily rates it
    highly. The NR-IQA panel inherits that blindness -- all four heads are
    per-frame quality regressors.
  - `temporal_flickering` is a mean abs diff between ADJACENT frames. Drift is
    slow and monotone by construction, so its adjacent-frame delta is ~0. A clip
    can slide from neutral to fully cyan over 30 s with a perfect flicker score.
  - `background_consistency` is CLIP feature cosine similarity, which is trained
    to be largely invariant to exactly this kind of global photometric shift.

So a composite score would average the axis where Pyramid Forcing helps against
an axis where it may not, and report the mean as if it were one effect. That is
the specific outcome this file exists to prevent.

WHAT IT MEASURES
----------------
The first quintile of frames is the reference (not frame 0 alone -- a single
frame makes the statistic hostage to one noisy sample). Every later frame is
compared to it:

  sat_drift      mean HSV saturation, last quintile - first. Positive =
                 oversaturation, the failure mode observed by eye. Its absolute
                 magnitude is `sat_drift_abs`.
  lum_drift      mean luma (Rec.709), last - first. Exposure walk. Its absolute
                 magnitude is `lum_drift_abs`.
  hue_drift      circular mean hue shift in degrees, saturation-weighted so
                 near-grey pixels (whose hue is numerically unstable) do not
                 dominate. Reported as a SIGNED shift; its magnitude is
                 `hue_drift_abs`. Undefined when either endpoint quintile has
                 no stable chromatic resultant.
  deltae_final   mean CIE76 dE from each last-quintile sampled frame's mean Lab
                 colour to the first-quintile reference mean Lab. One scalar for
                 "how far did the late palette move", in perceptual units and
                 direction-agnostic.
  deltae_auc     mean dE over ALL frames, not just the end. Separates "drifted
                 early and held" from "drifted only at the end" -- two clips can
                 share deltae_final and differ entirely in when it happened.

DIRECTION: the `*_abs` and `deltae_*` magnitudes are LOWER IS BETTER (0 =
palette never moved). The three signed columns diagnose *which way* it moved;
they have no monotone quality direction and must not be used for win rates.

WHAT IT DOES NOT MEASURE
------------------------
It cannot tell drift from legitimate content change. A prompt that says
"sunset" SHOULD shift hue and luma, and this will score it as drift. That is
acceptable only because the comparison is paired: both arms get the same 128
prompts, so prompt-driven colour change is common-mode and cancels in the
per-prompt difference. Never report these as absolute quality numbers for a
single arm -- run them through compare_groups.py.

It is also blind to a frozen clip, like everything else here: a video that
stops updating has zero drift and a perfect score. Report alongside VBench's
`dynamic_degree`.

Usage:
    python scripts/run_color_drift.py \
        --video-root output/g3-30s \
        --output outputs/g3-30s/color_drift.csv \
        --frame-stride 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .metric_common import (
        THREADS,
        add_common_args,
        discover_videos,
        guard_existing,
        logger,
        shard,
        write_results,
    )
except ImportError:
    from metric_common import (
        THREADS,
        add_common_args,
        discover_videos,
        guard_existing,
        logger,
        shard,
        write_results,
    )

SIGNED_COLS = ["sat_drift", "lum_drift", "hue_drift"]
MAGNITUDE_COLS = [
    "sat_drift_abs",
    "lum_drift_abs",
    "hue_drift_abs",
    "deltae_final",
    "deltae_auc",
]
SCORE_COLS = SIGNED_COLS + MAGNITUDE_COLS
DIAGNOSTIC_COLS = ["hue_ref_resultant", "hue_last_resultant"]
HUE_RESULTANT_EPS = 1e-6


def read_frames(video_path: str, stride: int) -> np.ndarray:
    """Every `stride`-th frame as uint8 RGB, matching run_nriqa_panel."""
    import decord

    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(video_path, num_threads=min(THREADS, 4))
    idx = list(range(0, len(vr), stride))
    return vr.get_batch(idx).asnumpy()


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 sRGB -> (N, 3) CIE Lab, D65. Plain numpy, no skimage."""
    c = rgb.astype(np.float64) / 255.0
    # sRGB inverse companding.
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = lin @ m.T
    xyz /= np.array([0.95047, 1.0, 1.08883])  # D65 white
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1
    )


def _hsv_sat_hue(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (mean saturation in [0,1], hue in radians as a complex mean).

    Hue is circular, so averaging the angle is wrong (350 deg and 10 deg average
    to 180, not 0). Sum unit vectors weighted by saturation instead: grey pixels
    have an unstable hue and near-zero weight, which is the behaviour we want.
    """
    c = frames.astype(np.float32) / 255.0
    mx = c.max(axis=-1)
    mn = c.min(axis=-1)
    diff = mx - mn
    sat = np.where(mx > 1e-8, diff / np.maximum(mx, 1e-8), 0.0)

    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    # Standard HSV hue in [0, 6), then to radians.
    h = np.zeros_like(mx)
    d = np.maximum(diff, 1e-8)
    h = np.where(mx == r, ((g - b) / d) % 6, h)
    h = np.where(mx == g, (b - r) / d + 2, h)
    h = np.where(mx == b, (r - g) / d + 4, h)
    h = np.where(diff <= 1e-8, 0.0, h) * (np.pi / 3)

    ax = tuple(range(1, frames.ndim - 1))
    w = sat
    vec = (w * np.cos(h)).sum(axis=ax) + 1j * (w * np.sin(h)).sum(axis=ax)
    # Divide by pixel count, NOT by sum(saturation). The vector magnitude then
    # carries the frame's total chroma: a near-grey frame cannot contribute an
    # arbitrary but unit-length hue direction to the quintile mean.
    vec /= float(np.prod(frames.shape[1:-1]))
    return sat.mean(axis=ax), vec


def color_drift(frames: np.ndarray) -> dict[str, float]:
    n = len(frames)
    if n < 5:
        return {c: float("nan") for c in SCORE_COLS + DIAGNOSTIC_COLS}
    k = max(1, n // 5)

    sat, hue_vec = _hsv_sat_hue(frames)
    lum = (
        frames[..., 0].astype(np.float32) * 0.2126
        + frames[..., 1].astype(np.float32) * 0.7152
        + frames[..., 2].astype(np.float32) * 0.0722
    ).mean(axis=tuple(range(1, frames.ndim - 1))) / 255.0

    # Per-frame mean RGB -> Lab. Averaging in RGB then converting is not the same
    # as averaging in Lab, but it is the palette's mean colour that we want, and
    # it keeps this O(frames) instead of O(pixels) in the Lab transform.
    mean_rgb = frames.reshape(n, -1, 3).mean(axis=1)
    lab = _srgb_to_lab(np.clip(mean_rgb, 0, 255))
    ref_lab = lab[:k].mean(axis=0)
    de = np.sqrt(((lab - ref_lab) ** 2).sum(axis=1))

    ref_hue = hue_vec[:k].mean()
    last_hue = hue_vec[-k:].mean()
    ref_resultant = float(abs(ref_hue))
    last_resultant = float(abs(last_hue))
    # Angle between the two resultant vectors, in degrees, wrapped to (-180, 180].
    # Both endpoints need a stable chromatic direction: a grey final quintile is
    # just as undefined as a grey reference quintile.
    dh = (
        float(np.degrees(np.angle(last_hue * np.conj(ref_hue))))
        if min(ref_resultant, last_resultant) > HUE_RESULTANT_EPS
        else float("nan")
    )

    sat_drift = float(sat[-k:].mean() - sat[:k].mean())
    lum_drift = float(lum[-k:].mean() - lum[:k].mean())
    return {
        "sat_drift": sat_drift,
        "sat_drift_abs": abs(sat_drift),
        "lum_drift": lum_drift,
        "lum_drift_abs": abs(lum_drift),
        "hue_drift": dh,
        "hue_drift_abs": abs(dh),
        "hue_ref_resultant": ref_resultant,
        "hue_last_resultant": last_resultant,
        "deltae_final": float(de[-k:].mean()),
        "deltae_auc": float(de.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(ap)
    ap.add_argument(
        "--frame-stride",
        type=int,
        default=8,
        help="sample every Nth frame (8 at 16 fps = 2 fps). Drift is slow, so this only needs to "
        "resolve the trend, not the motion. DISCLOSE THIS in the paper.",
    )
    args = ap.parse_args()

    out_path = Path(args.output)
    guard_existing(out_path, getattr(args, "force", False))

    df = discover_videos(Path(args.video_root), args.groups, getattr(args, "limit", None))
    df = shard(df, args.num_shards, args.shard_index)

    rows: list[dict] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="color drift"):
        try:
            frames = read_frames(row["video_path"], args.frame_stride)
        except (OSError, RuntimeError, ValueError) as e:
            logger.warning("decode failed for %s/%s: %s", row["group"], row["video_id"], e)
            continue
        rec = {
            "video_id": row["video_id"],
            "group": row["group"],
            "n_frames_scored": len(frames),
            "frame_stride": args.frame_stride,
        }
        rec.update(color_drift(frames))
        rows.append(rec)

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("no videos scored")
    write_results(out, out_path, SCORE_COLS)
    logger.info(
        "magnitude columns %s are LOWER IS BETTER; signed columns %s "
        "have no quality direction. Pair all of them with dynamic_degree "
        "(a frozen clip scores a perfect 0)",
        MAGNITUDE_COLS,
        SIGNED_COLS,
    )


if __name__ == "__main__":
    main()
