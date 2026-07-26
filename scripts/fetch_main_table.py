#!/usr/bin/env python3
"""
fetch_main_table.py
One-shot fetch of every video behind the paper's main quantitative table
(Table 1: "Quantitative comparison on long video generation").

The table has 8 rows x 2 durations = 16 groups x 128 MovieGen prompts = 2048
videos, ~44 GiB total.

Layout produced is exactly what the t2v-eval YAML configs expect:

    <dest>/<exp>/<group>/prompts.csv
    <dest>/<exp>/<group>/video_000.mp4 ... video_127.mp4

so a config can point at `local_video_dir: <dest>/<exp>` directly.

Usage
-----
    # inspect first, download nothing
    python scripts/fetch_main_table.py \
        --repo-id <authorized-dataset-repo> --dest ./local --dry-run

    # everything (~44 GiB for the validated bundle)
    python scripts/fetch_main_table.py \
        --repo-id <authorized-dataset-repo> --dest ./local

    # just the 30s half
    python scripts/fetch_main_table.py \
        --repo-id <authorized-dataset-repo> --dest ./local --duration 30s

    # a couple of rows
    python scripts/fetch_main_table.py \
        --repo-id <authorized-dataset-repo> --dest ./local \
        --rows self-forcing pyramid-forcing

    # also write the matching t2v-eval configs
    python scripts/fetch_main_table.py \
        --repo-id <authorized-dataset-repo> --dest ./local \
        --emit-config configs/

For a private repository, authenticate with `hf auth login`, --token, or
HF_TOKEN. The caller is responsible for having access to the supplied repo id.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO_TYPE = "dataset"
N_PROMPTS = 128


@dataclass(frozen=True)
class Row:
    """One row of Table 1, for one duration."""

    key: str  # stable short name, used by --rows
    group: str  # directory name written locally; matches YAML groups[].name
    remote: str  # prefix inside the HF dataset repo
    label: str  # how the row is printed in the paper
    duration: str  # "30s" | "60s"


# ---------------------------------------------------------------------------
# Table 1 -> HF repo mapping.
#
# NOTE the two "+ Pyramid Forcing" rows on Self Forcing. The validated dataset
# bundle exposes them under the *best10* sweep directories, not the top-level
# `pyramid-forcing-{30,60}s/` directories. The 30s best10 videos are a public
# proxy run rather than the source of the printed Table 1 row, so evaluations
# fetched here must be reported as their own 128-prompt protocol.
# ---------------------------------------------------------------------------
ROWS: list[Row] = [
    # ---- 30 seconds -------------------------------------------------------
    Row("causvid", "causvid-30s", "CausVid-30s", "CausVid", "30s"),
    Row("rolling-forcing", "rolling-forcing-30s", "rolling-forcing-30s", "Rolling Forcing", "30s"),
    Row("longlive", "longlive-30s", "longlive-30s", "LongLive", "30s"),
    Row("self-forcing", "self-forcing-30s", "self-forcing-30s", "Self Forcing", "30s"),
    Row("deep-forcing", "deep-forcing-30s", "deep-forcing-30s", "+ Deep Forcing", "30s"),
    Row(
        "pyramid-forcing",
        "pyramid-forcing-30s",
        "pyramid-forcing-fftv3-prompts128-30s/pyramid-forcing-best10-30s",
        "+ Pyramid Forcing",
        "30s",
    ),
    Row("causal-forcing", "causal-forcing-30s", "causal-forcing-30s", "Causal Forcing", "30s"),
    Row(
        "causal-forcing-pyramid",
        "causal-forcing-pyramid-30s",
        "causal-forcing-pyramid-30s",
        "+ Pyramid Forcing (on Causal)",
        "30s",
    ),
    # ---- 60 seconds -------------------------------------------------------
    Row("causvid", "causvid-60s", "CausVid-60s", "CausVid", "60s"),
    Row("rolling-forcing", "rolling-forcing-60s", "rolling-forcing-60s", "Rolling Forcing", "60s"),
    Row("longlive", "longlive-60s", "longlive-60s", "LongLive", "60s"),
    Row("self-forcing", "self-forcing-60s", "self-forcing-60s", "Self Forcing", "60s"),
    Row("deep-forcing", "deep-forcing-60s", "deep-forcing-60s", "+ Deep Forcing", "60s"),
    Row(
        "pyramid-forcing",
        "pyramid-forcing-60s",
        "pyramid-forcing-fftv3-prompts128-60s/pyramid-forcing-best10-60s",
        "+ Pyramid Forcing",
        "60s",
    ),
    Row("causal-forcing", "causal-forcing-60s", "causal-forcing-60s", "Causal Forcing", "60s"),
    Row(
        "causal-forcing-pyramid",
        "causal-forcing-pyramid-60s",
        "causal-forcing-pyramid-60s",
        "+ Pyramid Forcing (on Causal)",
        "60s",
    ),
]

# Experiment (= output subdirectory) each duration belongs to.
EXP_BY_DURATION = {"30s": "main-table-30s", "60s": "main-table-60s"}

# Generation protocol per duration, copied from the existing
# configs/prompts128-{30,60}s.yaml rather than derived. Latent frames x VAE
# stride 4 = actual frames; VBench-Long then samples ~60% of those.
#
# Do NOT compute 60s by doubling 30s: the sanctioned value is 243 latent, not
# 246, and ffprobe reports 969 real frames in the 60s clips (30s clips report
# 489 against a nominal 492). Guessing 246/984/590 here produced a config that
# ran VBench at the wrong protocol.
PROTOCOL = {
    "30s": {"latent_frames": 123, "actual_frames": 492, "num_frames": 295},
    "60s": {"latent_frames": 243, "actual_frames": 972, "num_frames": 583},
}


def select_rows(duration: str, row_keys: list[str] | None) -> list[Row]:
    rows = [r for r in ROWS if duration in ("all", r.duration)]
    if row_keys:
        wanted = set(row_keys)
        unknown = wanted - {r.key for r in ROWS}
        if unknown:
            known = sorted({r.key for r in ROWS})
            raise SystemExit(f"unknown --rows value(s): {sorted(unknown)}\nknown keys: {known}")
        rows = [r for r in rows if r.key in wanted]
    return rows


def remote_sizes(api: HfApi, repo_id: str, revision: str | None) -> dict[str, int]:
    """path -> byte size for every file in the repo."""
    sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(
        repo_id=repo_id, repo_type=REPO_TYPE, revision=revision, recursive=True, expand=True
    ):
        size = getattr(entry, "size", None)
        if size:
            sizes[entry.path] = size
    return sizes


def plan(
    rows: list[Row], sizes: dict[str, int], repo_id: str
) -> tuple[list[tuple[Row, int, int]], int]:
    """Return [(row, n_mp4, bytes)] plus the total, and hard-fail on a bad mapping."""
    out: list[tuple[Row, int, int]] = []
    total = 0
    missing: list[Row] = []
    for row in rows:
        prefix = row.remote + "/"
        mp4s = [p for p in sizes if p.startswith(prefix) and p.endswith(".mp4")]
        if not mp4s:
            missing.append(row)
            continue
        nbytes = sum(sizes[p] for p in mp4s)
        total += nbytes
        out.append((row, len(mp4s), nbytes))
    if missing:
        lines = "\n".join(f"  {r.group:<30} -> {r.remote}" for r in missing)
        raise SystemExit(
            f"these rows resolved to no .mp4 in {repo_id}:\n{lines}\n"
            "The repo layout changed, or the token cannot see it."
        )
    return out, total


def human(nbytes: int) -> str:
    return f"{nbytes / 2**30:.2f} GiB"


def fetch_row(
    row: Row,
    dest_root: Path,
    repo_id: str,
    revision: str | None,
    token: str | None,
    workers: int,
    cache_dir: Path | None,
) -> Path:
    exp_dir = dest_root / EXP_BY_DURATION[row.duration] / row.group
    exp_dir.mkdir(parents=True, exist_ok=True)

    snap = snapshot_download(
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        revision=revision,
        token=token,
        allow_patterns=[f"{row.remote}/*"],
        max_workers=workers,
        cache_dir=str(cache_dir) if cache_dir else None,
    )

    src = Path(snap) / row.remote
    for item in sorted(src.iterdir()):
        if item.is_dir():
            continue
        target = exp_dir / item.name
        if target.exists() and target.stat().st_size == item.stat().st_size:
            continue
        # snapshot_download hands back symlinks into the blob store; copy so the
        # eval tree survives a `hf cache prune`.
        shutil.copy2(item, target)
    return exp_dir


CONFIG_TEMPLATE = """\
# =============================================================================
# T2V-Eval configuration - {exp}
# Generated by scripts/fetch_main_table.py for the validated benchmark bundle.
# The 30s Self-arm Pyramid group is a proxy run, not the printed Table 1 source.
# ({duration} half: {n_groups} groups x {n_prompts} MovieGen prompts).
# =============================================================================

dataset:
  repo_id: "{repo_id}"
  split: "train"
  use_local_videos: true
  local_video_dir: "{local_video_dir}"
  prompt_files_by_group:
{prompt_files}
  prompt_file: "{fallback_prompt}"
  video_dir: "videos/{exp}"

groups:
{groups}

protocol:
  fps_eval: 8
  num_frames: {num_frames}
  resize: 256
  frame_sampling: "uniform"
  frame_padding: "loop"

metrics:
  enabled:
    - "vbench_temporal"

  vbench:
    enabled: true
    backend: "vbench_long"
    use_long: true
    strict_integrity: true
    require_full_coverage: true
    group_mismatch_warn_only: false
    preprocess_workers: 16
    slow_dims_fused: true
    slow_dims_decode_total_workers: 16
    slow_dims_decode_prefetch: 8
    slow_dims_decode_backend: "decord"
    slow_dims_shard_mode: "clip"
    appearance_style_batch_enable: true
    appearance_style_batch_size: 16
    dynamic_degree_batch_enable: true
    dynamic_degree_pair_batch_size: 8
    batch_accel_fp16_enable: false
    batch_accel_strict_fp32: true
    scale_to_percent: []
    profile_output: "group_summary_lite12d.csv"
    dimension_profile: "long_12"
    mode: "long_custom_input"
    use_semantic_splitting: false
    clip_length_config: "clip_length_mix.yaml"
    static_filter_flag: false
    scene_threshold: 35.0
    sb_clip2clip_feat_extractor: "dino"
    bg_clip2clip_feat_extractor: "clip"
    subtasks:
      - "subject_consistency"
      - "background_consistency"
      - "temporal_flickering"
      - "motion_smoothness"
      - "temporal_style"
      - "appearance_style"
      - "scene"
      - "human_action"
      - "overall_consistency"
      - "dynamic_degree"
      - "imaging_quality"
      - "aesthetic_quality"

runtime:
  device: "cuda"
  batch_size: 1
  num_workers: 4
  seed: 42

paths:
  cache_dir: "./eval_cache"
  output_dir: "./outputs/{exp}"
  metadata_file: "metadata.csv"
  processed_metadata: "processed_metadata.csv"
  per_video_metrics: "per_video_metrics.csv"
  group_summary: "group_summary.csv"
  runtime_csv: "runtime.csv"
  figures_dir: "./outputs/{exp}/figs"
  experiment_output: "{exp}.csv"

logging:
  level: "INFO"
  log_file: "./outputs/{exp}/eval.log"
  console: true
"""


def emit_config(
    rows: list[Row], duration: str, dest_root: Path, out_dir: Path, repo_id: str
) -> Path:
    exp = EXP_BY_DURATION[duration]
    local_video_dir = f"{dest_root.as_posix()}/{exp}"
    prompt_files = "\n".join(
        f'    {r.group}: "{local_video_dir}/{r.group}/prompts.csv"' for r in rows
    )
    groups = "\n".join(
        f'  - name: "{r.group}"\n'
        f'    description: "{r.label} ({r.duration})"\n'
        f"    latent_frames: {PROTOCOL[duration]['latent_frames']}\n"
        f"    actual_frames: {PROTOCOL[duration]['actual_frames']}"
        for r in rows
    )
    text = CONFIG_TEMPLATE.format(
        exp=exp,
        duration=duration,
        n_groups=len(rows),
        n_prompts=N_PROMPTS,
        repo_id=repo_id,
        local_video_dir=local_video_dir,
        prompt_files=prompt_files,
        fallback_prompt=f"{local_video_dir}/{rows[0].group}/prompts.csv",
        groups=groups,
        num_frames=PROTOCOL[duration]["num_frames"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{exp}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--repo-id",
        required=True,
        help="authorized Hugging Face dataset repo containing the validated bundle",
    )
    ap.add_argument("--dest", required=True, help="root for the eval tree, e.g. ./local")
    ap.add_argument(
        "--duration", default="all", choices=["all", "30s", "60s"], help="which half of Table 1"
    )
    ap.add_argument(
        "--rows",
        nargs="*",
        default=None,
        help=f"subset by row key; known: {sorted({r.key for r in ROWS})}",
    )
    ap.add_argument("--revision", default=None, help="git revision of the dataset repo")
    ap.add_argument("--token", default=None, help="HF token (default: `hf auth login` state)")
    ap.add_argument("--workers", type=int, default=8, help="parallel file downloads")
    ap.add_argument("--cache-dir", default=None, help="HF cache dir (put it on a big volume)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument(
        "--emit-config",
        default=None,
        metavar="DIR",
        help="also write a t2v-eval YAML per duration into DIR",
    )
    args = ap.parse_args()

    # Preserve relative paths in emitted configs instead of silently embedding
    # the operator's absolute home directory.
    dest_root = Path(args.dest).expanduser()
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None

    api = HfApi(token=args.token)
    rows = select_rows(args.duration, args.rows)
    if not rows:
        raise SystemExit("no rows selected")

    sizes = remote_sizes(api, args.repo_id, args.revision)
    planned, total = plan(rows, sizes, args.repo_id)

    print(f"repo   : {args.repo_id} @ {args.revision or 'main'}")
    print(f"dest   : {dest_root}")
    print(f"rows   : {len(planned)}\n")
    print(f"{'group':<30} {'paper row':<32} {'#mp4':>5} {'size':>10}")
    print("-" * 82)
    for row, n, nbytes in planned:
        print(f"{row.group:<30} {row.label:<32} {n:>5} {human(nbytes):>10}")
    print("-" * 82)
    print(f"{'TOTAL':<69} {human(total):>10}\n")

    short = [(r, n) for r, n, _ in planned if n != N_PROMPTS]
    for row, n in short:
        print(f"WARNING: {row.group} has {n} mp4, expected {N_PROMPTS}", file=sys.stderr)

    if args.dry_run:
        print("--dry-run: nothing downloaded")
        return

    for i, (row, n, nbytes) in enumerate(planned, 1):
        print(f"[{i}/{len(planned)}] {row.group}  ({n} videos, {human(nbytes)}) <- {row.remote}")
        out = fetch_row(
            row, dest_root, args.repo_id, args.revision, args.token, args.workers, cache_dir
        )
        got = len(list(out.glob("*.mp4")))
        print(f"          -> {out}  ({got} mp4 on disk)")

    if args.emit_config:
        out_dir = Path(args.emit_config)
        for duration in sorted({r.duration for r in rows}):
            drows = [r for r in rows if r.duration == duration]
            path = emit_config(drows, duration, dest_root, out_dir, args.repo_id)
            print(f"config  -> {path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
