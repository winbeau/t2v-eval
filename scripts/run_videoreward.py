#!/usr/bin/env python3
"""
run_videoreward.py
VideoReward / VideoAlign (NeurIPS 2025, Kling / KwaiVGI) scored in 5-second
windows.

VideoReward is a Qwen2-VL-2B reward model fine-tuned on large-scale pairwise
HUMAN preference data. It emits three scalars per (prompt, video):

    VQ  Visual Quality   <-> VBench imaging_quality / aesthetic_quality
    MQ  Motion Quality   <-> see the warning below; do NOT map this to
                             motion_smoothness or temporal_flickering
    TA  Text Alignment   <-> VBench overall_consistency

It is the only metric in this set with a genuine human-preference pedigree,
which is why it is worth the separate environment.

WHY 5-SECOND WINDOWS
--------------------
Every video this model saw during training and during its human validation was
3-6 seconds (VideoGen-RewardBench is 4-6 s). Feeding it a 30 s or 60 s clip is
a 10-20x extrapolation past anything validated, and the resulting number would
carry none of the human-preference authority that is the entire reason for
using it. Scoring 5 s windows keeps every forward pass inside the training
distribution; the per-window mean AND slope are then both defensible.

WHY MQ IS NOT MOTION SMOOTHNESS
-------------------------------
The checkpoint's own config sets fps=2.0. On 16 fps source that means
consecutive sampled frames are 8 source frames (0.5 s) apart, so the model
never observes an adjacent frame pair. VBench's motion_smoothness interpolates
adjacent frames and temporal_flickering measures adjacent-frame deltas. Raising
fps to expose them would blow past the 32k context. In-distribution and
motion-resolving are mutually exclusive here, so MQ is reported as its own
quantity and is not claimed to corroborate any VBench temporal dimension.

REPORT DIFFERENCES, NOT ABSOLUTE SCORES
---------------------------------------
The maintainer states the raw rewards are unbounded and only
r_chosen - r_rejected is meaningful. The shipped z-norm constants
(VQ 3.6757/2.2476, MQ 1.1646/1.3811, TA 2.8105/2.5121) were fit on a 3-6 s
distribution and do not transfer, so normalisation is OFF by default here.
Report per-prompt paired differences and win-rate against the baseline group.
TA is the model's weakest head on VideoGen-RewardBench (53.80 with ties vs
VQ 59.68) - lead with VQ.

Usage:
    FORCE_QWENVL_VIDEO_READER=torchvision \
    PYTHONPATH=/path/to/VideoAlign:scripts \
    /path/to/VideoAlign/.venv/bin/python scripts/run_videoreward.py \
        --videoalign-root /path/to/VideoAlign \
        --video-root local/main-table-30s \
        --output outputs/main-table-30s/videoreward.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# vision_process reads this at import time. decord raises NotImplementedError
# the moment video_start/video_end are present, so the torchvision backend is
# mandatory for windowed scoring.
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

try:
    from .metric_common import (
        THREADS,
        add_common_args,
        apply_torch_thread_cap,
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
        apply_torch_thread_cap,
        discover_videos,
        guard_existing,
        logger,
        shard,
        write_results,
    )

DEFAULT_WINDOW_SECONDS = 5.0
HEADS = ["VQ", "MQ", "TA"]


def build_inferencer(videoalign_root: Path, device: str, window_seconds: float):
    """Subclass rather than patch, so the vendored checkout stays pristine.

    `prepare_batch` builds the chat payload without video_start/video_end, so
    the base class can only ever score a whole file. Overriding it is the
    smallest change that yields windowing.
    """
    import torch
    from inference import VideoVLMRewardInference
    from prompt_template import build_prompt
    from vision_process import process_vision_info

    class WindowedInference(VideoVLMRewardInference):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.window_bounds: list[tuple[float, float]] | None = None

        def prepare_batch(self, video_paths, prompts, fps=None, num_frames=None, max_pixels=None):
            if self.window_bounds is None:
                return super().prepare_batch(video_paths, prompts, fps, num_frames, max_pixels)

            fps = self.data_config.fps if fps is None else fps
            max_pixels = self.data_config.max_frame_pixels if max_pixels is None else max_pixels

            chat_data = []
            for video_path, prompt, (start, end) in zip(
                video_paths, prompts, self.window_bounds, strict=True
            ):
                chat_data.append(
                    [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "video",
                                    "video": f"file://{video_path}",
                                    "max_pixels": max_pixels,
                                    "fps": fps,
                                    "sample_type": self.data_config.sample_type,
                                    "video_start": float(start),
                                    "video_end": float(end),
                                },
                                {
                                    "type": "text",
                                    "text": build_prompt(
                                        prompt,
                                        self.data_config.eval_dim,
                                        self.data_config.prompt_template_type,
                                    ),
                                },
                            ],
                        }
                    ]
                )

            image_inputs, video_inputs = process_vision_info(chat_data)
            batch = self.processor(
                text=self.processor.apply_chat_template(
                    chat_data, tokenize=False, add_generation_prompt=True
                ),
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                videos_kwargs={"do_rescale": True},
            )
            return self._prepare_inputs(batch)

    ckpt = videoalign_root / "checkpoints"
    if not (ckpt / "model_config.json").exists():
        raise SystemExit(f"VideoReward checkpoint not found under {ckpt}")

    inferencer = WindowedInference(str(ckpt), device=device, dtype=torch.bfloat16)
    logger.info(
        "VideoReward loaded: fps=%s max_pixels=%s sample_type=%s window=%.1fs",
        inferencer.data_config.fps,
        inferencer.data_config.max_frame_pixels,
        inferencer.data_config.sample_type,
        window_seconds,
    )
    return inferencer


def duration_of(video_path: str) -> float:
    import decord

    vr = decord.VideoReader(str(video_path), num_threads=2)
    return len(vr) / float(vr.get_avg_fps())


def second_windows(duration: float, win: float) -> list[tuple[float, float]]:
    """Non-overlapping [start, end) second-windows; short tail merges backwards."""
    if duration <= win:
        return [(0.0, duration)]
    bounds = []
    t = 0.0
    while t < duration - 1e-6:
        bounds.append((t, min(t + win, duration)))
        t += win
    if len(bounds) >= 2 and (bounds[-1][1] - bounds[-1][0]) < win / 2:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    return bounds


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(ap)
    ap.add_argument("--videoalign-root", required=True, help="path to the cloned VideoAlign repo")
    ap.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help=f"seconds per window (default {DEFAULT_WINDOW_SECONDS}); the model was "
        "trained and human-validated on 3-6 s only",
    )
    ap.add_argument("--batch-size", type=int, default=4, help="windows per forward")
    ap.add_argument(
        "--normalize",
        action="store_true",
        help="apply the shipped z-norm constants. OFF by default: they were fit "
        "on a 3-6 s distribution and do not transfer to 30-60 s clips.",
    )
    args = ap.parse_args()

    root = Path(args.videoalign_root).resolve()
    if not (root / "inference.py").exists():
        raise SystemExit(f"not a VideoAlign checkout: {root}")

    # VideoAlign's repo root contains a `datasets/` DIRECTORY (example data).
    # Once the root is on sys.path ahead of site-packages, that directory
    # shadows the HuggingFace `datasets` package as an empty namespace package,
    # and `train_reward.py`'s `from datasets import load_dataset` dies with
    # "cannot import name 'load_dataset' from 'datasets' (unknown location)".
    # Binding the real package into sys.modules first wins, without reordering
    # sys.path -- reordering would instead let site-packages shadow the repo's
    # own `data`/`utils`/`inference` modules, which is the worse failure.
    import datasets  # noqa: F401

    sys.path.insert(0, str(root))

    out_path = Path(args.output)
    guard_existing(out_path, args.force)

    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("VideoReward needs CUDA (flash-attn 2 is required at 60 s)")

    apply_torch_thread_cap()
    logger.info("thread cap: %d per process", THREADS)

    inferencer = build_inferencer(root, device, args.window_seconds)

    df = discover_videos(Path(args.video_root), args.groups, args.limit)
    df = shard(df, args.num_shards, args.shard_index)

    no_prompt = int((df["prompt"] == "").sum())
    if no_prompt:
        raise SystemExit(
            f"{no_prompt} videos have no prompt text; TA is meaningless without it. "
            "Check that prompts.csv exists in every group directory."
        )

    results: list[dict] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="VideoReward"):
        try:
            dur = duration_of(row["video_path"])
        except Exception as e:
            logger.warning("decode failed for %s/%s: %s", row["group"], row["video_id"], e)
            continue

        wins = second_windows(dur, args.window_seconds)
        per_head: dict[str, list[float]] = {h: [] for h in HEADS}

        for i in range(0, len(wins), args.batch_size):
            chunk = wins[i : i + args.batch_size]
            inferencer.window_bounds = chunk
            try:
                rewards = inferencer.reward(
                    [row["video_path"]] * len(chunk),
                    [row["prompt"]] * len(chunk),
                    use_norm=args.normalize,
                )
            except Exception as e:
                logger.warning(
                    "windows %s failed on %s/%s: %s", chunk, row["group"], row["video_id"], e
                )
                continue
            finally:
                inferencer.window_bounds = None
            for r in rewards:
                for h in HEADS:
                    per_head[h].append(float(r[h]))

        if not per_head["VQ"]:
            logger.warning("no window scored for %s/%s", row["group"], row["video_id"])
            continue

        rec = {
            "video_id": row["video_id"],
            "group": row["group"],
            "duration_s": round(dur, 3),
            "n_windows": len(per_head["VQ"]),
        }
        for h in HEADS:
            vals = per_head[h]
            rec[h] = float(np.mean(vals))
            rec[f"{h}_first"] = float(vals[0])
            rec[f"{h}_last"] = float(vals[-1])
            if len(vals) >= 2:
                # Slope per window. This is the statistic VBench-Long cannot
                # produce: human-preference-aligned quality as a function of
                # position in a long clip.
                rec[f"{h}_slope"] = float(np.polyfit(np.arange(len(vals), dtype=float), vals, 1)[0])
        rec["Overall"] = rec["VQ"] + rec["MQ"] + rec["TA"]
        results.append(rec)

    out = pd.DataFrame(results)
    if out.empty:
        raise SystemExit("no videos scored")

    write_results(out, out_path, HEADS + ["Overall"] + [f"{h}_slope" for h in HEADS])
    logger.info(
        "Scores are UNNORMALISED and unbounded%s. Report per-prompt paired "
        "differences and win-rate against the baseline group, never absolute values. "
        "VQ <-> imaging_quality/aesthetic_quality, TA <-> overall_consistency. "
        "MQ is NOT a motion_smoothness proxy at fps=2.",
        (
            " (--normalize was passed; the constants were fit on 3-6 s video)"
            if args.normalize
            else ""
        ),
    )


if __name__ == "__main__":
    main()
