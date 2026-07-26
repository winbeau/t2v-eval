#!/usr/bin/env python3
"""
run_dover.py
DOVER (ICCV 2023) as an independent check on VBench-Long's `aesthetic_quality`
AND `imaging_quality`, in one forward pass.

DOVER emits two disentangled scores per clip:
    technical  - blur, noise, compression, distortion   (Swin-3D over fragments)
    aesthetic  - composition, colour, content appeal    (ConvNeXt-T over resized)
plus an ITU-style fusion of the two.

Neither shares anything with the VBench heads it corroborates: VBench's
`aesthetic_quality` is a LAION linear head on CLIP ViT-L/14, and its
`imaging_quality` is pyiqa's MUSIQ. Different architectures, different training
sets, different predictors.

THE 95-FRAME WINDOW IS A CORRECTNESS REQUIREMENT, NOT A STYLE CHOICE
--------------------------------------------------------------------
`UnifiedFrameSampler.get_frame_indices` takes a `train` flag and never reads it
(dover/datasets/dover_datasets.py), `__call__` does not forward it, and
`np.random` is never seeded. Whenever the clip is longer than the sampler needs,
it draws random clip offsets on every call. On a 60 s / 960-frame video the
aesthetic branch lands on an unseeded random ~3 % of frames, and two runs of the
same video overlap by a Jaccard of ~0.02. That is upstream issue #29, open since
May 2024.

Below 95 frames the aesthetic sampler has no slack left and becomes
deterministic (technical's threshold is 194). So this runner slices each video
into <= 82-frame windows and scores each window separately. That both fixes
reproducibility and keeps every window near DOVER's 8-10 s training
distribution -- and the per-window curve is the point anyway, since it exposes
quality decay across 30-60 s that a clip-level mean cannot.

Windowing is done by wrapping the sampler so its indices are computed within a
window and then offset, which means no re-encoding and no temporary files.

Run `--variance-check N` on a handful of videos before trusting any number: a
reviewer who reruns your metric and gets a different value is worse than not
having the metric.

Usage (note: DOVER lives in its own venv, torch 2.4 but incompatible pins):
    PYTHONPATH=/path/to/DOVER:scripts \
    /path/to/DOVER/.venv/bin/python scripts/run_dover.py \
        --dover-root /path/to/DOVER \
        --video-root local/main-table-30s \
        --output outputs/main-table-30s/dover.csv
"""

from __future__ import annotations

import argparse
import sys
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
        frame_windows,
        guard_existing,
        logger,
        shard,
        write_results,
    )
except ImportError:
    from metric_common import (
        THREADS,
        add_common_args,
        apply_torch_thread_cap,
        discover_videos,
        frame_windows,
        guard_existing,
        logger,
        shard,
        write_results,
    )

# DOVER's own normalisation constants (evaluate_one_video.py).
MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]

# Fusion exactly as shipped in evaluate_one_video.py::fuse_results.
# Note the SIGN on the aesthetic term: the repo adds 0.08285, it does not
# subtract it. Weights are technical 0.6104 / aesthetic 0.3896.
FUSE_TECH_MEAN, FUSE_TECH_STD, FUSE_TECH_W = 0.1107, 0.07355, 0.6104
FUSE_AES_OFFSET, FUSE_AES_STD, FUSE_AES_W = 0.08285, 0.03774, 0.3896

# 82 < 95, the aesthetic sampler's determinism threshold, with margin.
DEFAULT_WINDOW = 82


def fuse(technical: float, aesthetic: float) -> float:
    x = (technical - FUSE_TECH_MEAN) / FUSE_TECH_STD * FUSE_TECH_W + (
        aesthetic + FUSE_AES_OFFSET
    ) / FUSE_AES_STD * FUSE_AES_W
    return float(1.0 / (1.0 + np.exp(-x)))


class WindowedSampler:
    """Wrap a UnifiedFrameSampler so it samples inside [start, start+length).

    `spatial_temporal_view_decomposition` calls `sampler(len(reader), is_train)`.
    We ignore the total and hand the base sampler the window length instead,
    then shift the returned indices. Because length <= 82, the base sampler has
    no free offset to randomise over, so the result is deterministic.
    """

    def __init__(self, base, start: int, length: int):
        self.base = base
        self.start = start
        self.length = length

    def __call__(self, total_frames: int, train: bool = False):
        idx = np.asarray(self.base(self.length, train))
        return np.clip(idx + self.start, 0, total_frames - 1)


def cap_dover_decode_threads() -> None:
    """Make DOVER's internal decord readers respect the per-shard thread cap.

    `dover/datasets/dover_datasets.py` does `from decord import VideoReader` at
    import time and then constructs it with no `num_threads`, which decord
    reads as "use every core". Patching `decord.VideoReader` would be too late,
    so rebind the name inside the module that already imported it.
    """
    import decord
    from dover.datasets import dover_datasets

    original = dover_datasets.VideoReader

    def capped(*args, **kwargs):
        kwargs.setdefault("num_threads", min(THREADS, 4))
        return original(*args, **kwargs)

    dover_datasets.VideoReader = capped
    decord.VideoReader = capped


def build_model(dover_root: Path, device: str):
    import torch
    import yaml
    from dover.models import DOVER

    opt_path = dover_root / "dover.yml"
    with open(opt_path) as f:
        opt = yaml.safe_load(f)

    evaluator = DOVER(**opt["model"]["args"]).to(device)
    ckpt = dover_root / opt["test_load_path"].lstrip("./")
    if not ckpt.exists():
        raise SystemExit(f"DOVER checkpoint missing: {ckpt}")
    evaluator.load_state_dict(torch.load(ckpt, map_location=device))
    evaluator.eval()

    # val-l1080p is the config the official single-video script uses.
    dopt = opt["data"]["val-l1080p"]["args"]["sample_types"]
    return evaluator, dopt


def make_base_samplers(dopt: dict):
    from dover.datasets import UnifiedFrameSampler

    samplers = {}
    for stype, sopt in dopt.items():
        if "t_frag" not in sopt:
            samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"], sopt["num_clips"], sopt["frame_interval"]
            )
        else:
            samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"] // sopt["t_frag"],
                sopt["t_frag"],
                sopt["frame_interval"],
                sopt["num_clips"],
            )
    return samplers


def score_window(evaluator, dopt, base_samplers, video_path, start, length, device, seed=0):
    """Return {'technical': float, 'aesthetic': float} for one window.

    Scores are mapped by sample-type NAME, never by list position. The two are
    trivial to swap -- `results[0]` is technical, not aesthetic -- and a silent
    swap would invert both conclusions.

    The RNG is reseeded on every call. That is not belt-and-braces: the
    technical view goes through `get_spatial_fragments`, which draws random
    7x7 spatial fragment offsets on each invocation. Seeding once at startup is
    not enough, because each successive window advances the global RNG - which
    is exactly why the technical score moved by ~5e-3 between identical runs
    while aesthetic was bit-exact. Reseeding here pins the fragment grid, so
    every video and every window is scored through the same spatial pattern.
    That also makes the between-group comparison paired rather than noisy.
    """
    import random

    import torch
    from dover.datasets import spatial_temporal_view_decomposition

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mean = torch.FloatTensor(MEAN)
    std = torch.FloatTensor(STD)

    samplers = {k: WindowedSampler(v, start, length) for k, v in base_samplers.items()}
    views, _ = spatial_temporal_view_decomposition(str(video_path), dopt, samplers)

    for k, v in views.items():
        num_clips = dopt[k].get("num_clips", 1)
        views[k] = (
            ((v.permute(1, 2, 3, 0) - mean) / std)
            .permute(3, 0, 1, 2)
            .reshape(v.shape[0], num_clips, -1, *v.shape[2:])
            .transpose(0, 1)
            .to(device)
        )

    keys = list(views.keys())
    with torch.no_grad():
        raw = evaluator(views)
    return {k: float(r.mean().item()) for k, r in zip(keys, raw, strict=True)}


def n_frames_of(video_path: str) -> int:
    import decord

    return len(decord.VideoReader(str(video_path), num_threads=2))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(ap)
    ap.add_argument("--dover-root", required=True, help="path to the cloned DOVER repo")
    ap.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW,
        help=f"frames per window (default {DEFAULT_WINDOW}); >95 reintroduces the unseeded-sampler bug",
    )
    ap.add_argument(
        "--variance-check",
        type=int,
        default=0,
        help="score each video N times and report the spread instead of writing results",
    )
    ap.add_argument("--seed", type=int, default=0, help="seed for numpy/random/torch")
    args = ap.parse_args()

    dover_root = Path(args.dover_root).resolve()
    if not (dover_root / "dover").is_dir():
        raise SystemExit(f"not a DOVER checkout: {dover_root}")
    sys.path.insert(0, str(dover_root))

    out_path = Path(args.output)
    if not args.variance_check:
        guard_existing(out_path, args.force)

    if args.window > 95:
        logger.warning(
            "window=%d exceeds DOVER's aesthetic determinism threshold of 95 - "
            "scores will not be reproducible run to run (upstream issue #29)",
            args.window,
        )

    import random

    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA unavailable, falling back to CPU")
        device = "cpu"

    # Two independent sources of run-to-run variation, both closed here.
    #
    # (a) Frame sampling. UnifiedFrameSampler.get_frame_indices draws random
    #     clip offsets only when `tlength > fsize_t * frame_interval`. With the
    #     shipped val-l1080p config that means n > 192 for technical
    #     (fsize_t=32, fragments_t=3, interval=2 -> tlength = n//3) and n > 96
    #     for aesthetic (fsize_t=1, fragments_t=32, interval=2 -> tlength =
    #     n//32). A <=82-frame window is below both, so rnd_t is all zeros and
    #     sampling is already deterministic. Seeding anyway costs nothing and
    #     protects anyone who raises --window past 96.
    # (b) cuDNN kernel selection in the Swin-3D technical backbone. This one is
    #     real at window=82: without the settings below the technical score
    #     moves by ~1e-2 between identical runs while aesthetic (ConvNeXt) is
    #     bit-exact. That is the same order as the between-group differences we
    #     are trying to measure, so it is not ignorable.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    apply_torch_thread_cap()
    cap_dover_decode_threads()
    logger.info("thread cap: %d per process", THREADS)

    evaluator, dopt = build_model(dover_root, device)
    base_samplers = make_base_samplers(dopt)
    logger.info("DOVER loaded on %s; sample types = %s", device, list(dopt))

    df = discover_videos(Path(args.video_root), args.groups, args.limit)
    df = shard(df, args.num_shards, args.shard_index)

    if args.variance_check:
        logger.info(
            "variance check: %d repeats per video, window=%d", args.variance_check, args.window
        )
        for _, row in df.iterrows():
            n = n_frames_of(row["video_path"])
            start, end = frame_windows(n, args.window)[0]
            runs = [
                score_window(
                    evaluator,
                    dopt,
                    base_samplers,
                    row["video_path"],
                    start,
                    end - start,
                    device,
                    args.seed,
                )
                for _ in range(args.variance_check)
            ]
            for key in runs[0]:
                vals = [r[key] for r in runs]
                logger.info(
                    "%s/%s %-10s mean=%.6f std=%.2e range=%.2e",
                    row["group"],
                    row["video_id"],
                    key,
                    float(np.mean(vals)),
                    float(np.std(vals)),
                    float(np.ptp(vals)),
                )
        return

    results: list[dict] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="DOVER"):
        try:
            n = n_frames_of(row["video_path"])
        except Exception as e:
            logger.warning("decode failed for %s/%s: %s", row["group"], row["video_id"], e)
            continue

        wins = frame_windows(n, args.window)
        tech, aes, fused = [], [], []
        for start, end in wins:
            try:
                s = score_window(
                    evaluator,
                    dopt,
                    base_samplers,
                    row["video_path"],
                    start,
                    end - start,
                    device,
                    args.seed,
                )
            except Exception as e:
                logger.warning(
                    "window [%d,%d) failed on %s/%s: %s",
                    start,
                    end,
                    row["group"],
                    row["video_id"],
                    e,
                )
                continue
            tech.append(s["technical"])
            aes.append(s["aesthetic"])
            fused.append(fuse(s["technical"], s["aesthetic"]))

        if not tech:
            logger.warning("no window scored for %s/%s", row["group"], row["video_id"])
            continue

        rec = {
            "video_id": row["video_id"],
            "group": row["group"],
            "n_frames": n,
            "n_windows": len(tech),
            "dover_technical": float(np.mean(tech)),
            "dover_aesthetic": float(np.mean(aes)),
            "dover_overall": float(np.mean(fused)),
        }
        # Slope across windows: the long-video drift statistic. Positive means
        # quality improved over the clip, negative means it decayed.
        if len(tech) >= 2:
            x = np.arange(len(tech), dtype=float)
            rec["dover_technical_slope"] = float(np.polyfit(x, tech, 1)[0])
            rec["dover_aesthetic_slope"] = float(np.polyfit(x, aes, 1)[0])
            rec["dover_technical_first"] = float(tech[0])
            rec["dover_technical_last"] = float(tech[-1])
            rec["dover_aesthetic_first"] = float(aes[0])
            rec["dover_aesthetic_last"] = float(aes[-1])
        results.append(rec)

    out = pd.DataFrame(results)
    if out.empty:
        raise SystemExit("no videos scored")
    write_results(
        out,
        out_path,
        [
            "dover_technical",
            "dover_aesthetic",
            "dover_overall",
            "dover_technical_slope",
            "dover_aesthetic_slope",
        ],
    )
    logger.info(
        "technical <-> VBench imaging_quality; aesthetic <-> VBench aesthetic_quality. "
        "Report both alongside dynamic_degree: a frozen clip scores HIGHER on both."
    )


if __name__ == "__main__":
    main()
