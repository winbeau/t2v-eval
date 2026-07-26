#!/usr/bin/env python3
"""
run_nriqa_panel.py
Frame-wise no-reference IQA panel, as an independent check on VBench-Long's
`imaging_quality`.

Four blind IQA heads with deliberately decorrelated training sets:

    maniqa          multi-dimension attention ViT     KonIQ-10k
    topiq_nr-flive  top-down semantic -> distortion   FLIVE
    arniqa-kadid    self-supervised distortion mfld   KADID-10k
    clipiqa+        learned CLIP antonym prompts      no IQA regressor at all

WHY THOSE FOUR VARIANTS AND NOT THE DEFAULTS
--------------------------------------------
pyiqa's *default* weights for maniqa, topiq_nr and arniqa are all KonIQ-10k
regressors. Reporting those as "four independent metrics agree" invites the
obvious reply that they are four readouts of one human-MOS prior. The variants
above span four different training sets; the table this feeds should carry a
training-set column.

MUSIQ IS BANNED FROM THIS PANEL
-------------------------------
VBench's `imaging_quality` literally *is* pyiqa's MUSIQ
(`third_party/VBench/vbench/imaging_quality.py:4` does
`from pyiqa.archs.musiq_arch import MUSIQ`, looped per frame and averaged). So
`musiq` and `musiq-spaq` cannot be presented as corroborating evidence - that
is reproducing VBench's own internals and calling it a second opinion. The same
goes for the `-spaq` variants of topiq_nr and arniqa, since SPAQ is MUSIQ's
training set.

`--sanity-musiq` adds musiq-spaq anyway, for exactly one legitimate purpose:
confirming that this script's frame subset reproduces the VBench number. Any
column it produces is labelled `sanity_` and must never enter a results table
as an independent metric.

INTERPRETATION WARNING
----------------------
A clip that quietly freezes has cleaner, sharper, less-artifacted frames and
scores HIGHER on every metric here. Always report these alongside VBench's
`dynamic_degree` to show motion was preserved. VBench's own `imaging_quality`
has the identical blindness.

Usage:
    python scripts/run_nriqa_panel.py \
        --video-root local/main-table-30s \
        --output outputs/main-table-30s/nriqa_panel.csv \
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
        apply_torch_thread_cap,
        discover_videos,
        guard_existing,
        logger,
        quintile_trend,
        shard,
        write_results,
    )
except ImportError:
    from metric_common import (
        THREADS,
        add_common_args,
        apply_torch_thread_cap,
        discover_videos,
        guard_existing,
        logger,
        quintile_trend,
        shard,
        write_results,
    )

# metric name -> training set, for the disclosure column the rebuttal needs.
PANEL: dict[str, str] = {
    "maniqa": "KonIQ-10k",
    "topiq_nr-flive": "FLIVE",
    "arniqa-kadid": "KADID-10k",
    "clipiqa+": "prompt-based (no IQA regressor)",
}
SANITY_METRIC = "musiq-spaq"


def read_frames(video_path: str, stride: int) -> np.ndarray:
    """Every `stride`-th frame, full 832x480 resolution, uint8 RGB."""
    import decord

    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(video_path, num_threads=min(THREADS, 4))
    idx = list(range(0, len(vr), stride))
    return vr.get_batch(idx).asnumpy()


def score_frames(metric, frames: np.ndarray, device: str, batch_size: int) -> list[float]:
    import torch

    scores: list[float] = []
    for start in range(0, len(frames), batch_size):
        chunk = frames[start : start + batch_size]
        tensor = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        with torch.no_grad():
            out = metric(tensor)
        scores.extend(np.atleast_1d(out.squeeze().float().cpu().numpy()).tolist())
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(ap)
    ap.add_argument(
        "--frame-stride",
        type=int,
        default=8,
        help="score every Nth frame. 8 on 16 fps source = 2 fps. DISCLOSE THIS in the paper.",
    )
    ap.add_argument("--batch-size", type=int, default=8, help="frames per forward")
    ap.add_argument(
        "--metrics",
        nargs="*",
        default=list(PANEL),
        help=f"subset of the panel; default all of {list(PANEL)}",
    )
    ap.add_argument(
        "--sanity-musiq",
        action="store_true",
        help="also compute musiq-spaq as a `sanity_` column to check this frame "
        "subset reproduces VBench's imaging_quality. NOT independent evidence.",
    )
    args = ap.parse_args()

    out_path = Path(args.output)
    guard_existing(out_path, args.force)

    bad = set(args.metrics) - set(PANEL)
    if bad:
        raise SystemExit(f"unknown panel metric(s): {sorted(bad)}; known: {list(PANEL)}")
    banned = {m for m in args.metrics if "musiq" in m or m.endswith("-spaq")}
    if banned:
        raise SystemExit(
            f"refusing to report {sorted(banned)} as panel metrics - VBench's "
            "imaging_quality is MUSIQ itself. Use --sanity-musiq if you want the check."
        )

    import pyiqa
    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, falling back to CPU")
        device = "cpu"

    apply_torch_thread_cap()
    logger.info("pyiqa %s on %s, thread cap %d", pyiqa.__version__, device, THREADS)
    metric_names = list(args.metrics)
    if args.sanity_musiq:
        metric_names.append(SANITY_METRIC)

    metrics = {}
    for name in metric_names:
        logger.info("loading %s ...", name)
        metrics[name] = pyiqa.create_metric(name, device=device)

    df = discover_videos(Path(args.video_root), args.groups, args.limit)
    df = shard(df, args.num_shards, args.shard_index)

    results: list[dict] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="NR-IQA panel"):
        try:
            frames = read_frames(row["video_path"], args.frame_stride)
        except Exception as e:
            logger.warning("decode failed for %s/%s: %s", row["group"], row["video_id"], e)
            continue

        rec = {
            "video_id": row["video_id"],
            "group": row["group"],
            "n_frames_scored": len(frames),
            "frame_stride": args.frame_stride,
        }
        for name, metric in metrics.items():
            col = f"sanity_{name}" if name == SANITY_METRIC else name
            try:
                per_frame = score_frames(metric, frames, device, args.batch_size)
            except Exception as e:
                logger.warning("%s failed on %s/%s: %s", name, row["group"], row["video_id"], e)
                rec[col] = float("nan")
                continue
            first, last, delta = quintile_trend(per_frame)
            rec[col] = float(np.mean(per_frame))
            if name != SANITY_METRIC:
                # The drift statistic is the reason this runs on long video at
                # all: a clip-level mean cannot show decay across 30-60 s.
                rec[f"{col}_q1"] = first
                rec[f"{col}_q5"] = last
                rec[f"{col}_drift"] = delta
        results.append(rec)

    out = pd.DataFrame(results)
    if out.empty:
        raise SystemExit("no videos scored")

    score_cols = [c for c in out.columns if c in metrics or c.startswith("sanity_")]
    drift_cols = [c for c in out.columns if c.endswith("_drift")]
    write_results(out, out_path, score_cols + drift_cols)

    logger.info("training sets, for the disclosure column:")
    for name in args.metrics:
        logger.info("  %-16s %s", name, PANEL[name])
    if args.sanity_musiq:
        logger.info(
            "  %-16s %s",
            f"sanity_{SANITY_METRIC}",
            "SPAQ - VBench's own imaging_quality; NOT independent",
        )


if __name__ == "__main__":
    main()
