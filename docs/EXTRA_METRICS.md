# Non-VBench metrics for the rebuttal

Three metrics added to corroborate VBench-Long from independent models, plus
a fetch script for an authorized Hugging Face dataset bundle. The implementation
is path-agnostic; machine-specific paths, credentials, and proxy settings are
supplied by CLI arguments or environment variables.

---

## What these metrics do and do not cover

| Runner | Metric | Corroborates | Independent of VBench because |
|---|---|---|---|
| `run_nriqa_panel.py` | MANIQA, TOPIQ-NR-FLIVE, ARNIQA-KADID, CLIP-IQA+ | `imaging_quality` | four blind-IQA heads with four different training sets |
| `run_dover.py` | DOVER technical + aesthetic | `imaging_quality`, `aesthetic_quality` | Swin-3D fragments / ConvNeXt-T, unrelated to MUSIQ and the LAION head |
| `run_videoreward.py` | VideoReward VQ / MQ / TA | `overall_consistency` (TA), quality (VQ) | Qwen2-VL-2B trained on human pairwise preference |

### The coverage gap, stated plainly

Every one of these is per-frame or near-per-frame. **`subject_consistency`,
`background_consistency`, `motion_smoothness` and `temporal_flickering` remain
corroborated by VBench alone.** Those are exactly the dimensions a per-head KV
eviction policy is most likely to move, so do not present this set as broad
independent validation. It corroborates `imaging_quality`,
`aesthetic_quality` and `overall_consistency`, and nothing else.

### Two interpretation rules that are not optional

1. **A frozen clip scores higher on every IQA-family metric here.** Fewer
   artifacts per frame, nothing moving to get wrong. Always report these
   numbers next to VBench's `dynamic_degree` to show motion survived. VBench's
   own `imaging_quality` has the identical blindness.
2. **Never report pyiqa `musiq` or `musiq-spaq` as new evidence.** VBench's
   `imaging_quality` *is* `pyiqa.archs.musiq_arch.MUSIQ`
   (`third_party/VBench/vbench/imaging_quality.py:4`). The panel runner refuses
   those names; `--sanity-musiq` emits them under a `sanity_` prefix for the
   single legitimate use of checking that the frame subset reproduces the
   VBench number. Same reasoning bars `topiq_nr-spaq` and `arniqa-spaq`, since
   SPAQ is MUSIQ's training set.

---

## Which pixels get scored

These runners score the files under `--video-root` directly; they do not invoke
`preprocess_videos.py`. The repository also supports a 256x256 / 8 fps cache,
but its existence does **not** establish which pixels a separate VBench run
used. Verify the actual input from logs or archived artifacts instead of
inferring it from available code paths.

For claims that metric X corroborates VBench dimension Y *on the same frames*,
point both evaluations at an explicitly verified common input set and report
its resolution, frame rate, and codec. The benchmark that motivated these
runners was verified to use 832x480 / 16 fps source videos.

---

## Fetching the main-table videos

`scripts/fetch_main_table.py` maps the benchmark row names onto an authorized HF
dataset bundle. The validated bundle contains 8 rows x 2 durations = 16 groups,
128 MovieGen prompts each, about 44 GiB. Supply the repository explicitly:

```bash
python scripts/fetch_main_table.py \
  --repo-id <authorized-dataset-repo> --dest ./local --dry-run
python scripts/fetch_main_table.py \
  --repo-id <authorized-dataset-repo> --dest ./local --duration 30s
python scripts/fetch_main_table.py \
  --repo-id <authorized-dataset-repo> --dest ./local --emit-config configs/
```

The Self-arm Pyramid groups live under
`pyramid-forcing-fftv3-prompts128-{30,60}s/pyramid-forcing-best10-{30,60}s`, not
the top-level `pyramid-forcing-{30,60}s/` directories. The **30s best10 videos
are a proxy run, not the source of the printed Table 1 row**. Treat evaluations
fetched here as their own 128-prompt protocol rather than error bars on that row.

Output layout is what the eval configs expect:

```
local/main-table-30s/<group>/prompts.csv        # index,prompt (zero-padded)
local/main-table-30s/<group>/video_000.mp4 ...
```

---

## Network and credentials

Authenticate private Hugging Face repositories with `hf auth login`, `HF_TOKEN`,
or `--token`. Standard `HTTP_PROXY`, `HTTPS_PROXY`, and `ALL_PROXY` variables
are respected by the underlying clients. Do not commit token values or
machine-specific proxy endpoints.

`run_extra_metrics.sh` optionally sources the file named by `HF_ENV_FILE`; when
unset, it uses a local, gitignored `.hfenv` in the t2v-eval checkout if present.
The file may define `HF_TOKEN`, `HF_HOME`, and proxy variables. Keep model caches
and downloaded videos on a volume with enough space for the selected bundle.

---

## Environments

Their torch pins are mutually unsatisfiable, so three of the four live apart.

### t2v-eval itself (hosts the pyiqa panel)

```bash
uv sync --no-install-package detectron2
```

`detectron2` is a hard dependency in `pyproject.toml` but its source is a
GitHub URL, so resolution needs the git proxy above, and installing it needs a
CUDA build we do not want. It only powers the four GrIT dimensions
(`object_class`, `multiple_objects`, `spatial_relationship`, `color`) that the
12D profile skips anyway.

`pyiqa` must stay at **0.1.15.post2** — the only release compatible with
`transformers==4.49.0`. 0.1.16+ wants transformers>=5; <=0.1.14.1 pins
transformers==4.37.2. `uv sync` already resolves to it. `setuptools<81` matters
too: `openai-clip` imports `pkg_resources`, which setuptools 81 removed, and
CLIP-IQA+ fails without it.

### DOVER

```bash
git clone https://github.com/VQAssessment/DOVER.git
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python "torch==2.4.*" "torchvision==0.19.*" \
    decord scikit-video "timm<=1.0.12" opencv-python-headless einops pyyaml \
    scipy "numpy<2" pandas tqdm
curl -fL -o pretrained_weights/DOVER.pth \
    https://huggingface.co/teowu/DOVER/resolve/main/DOVER.pth      # 240 MB
curl -fL -o ~/.cache/torch/hub/checkpoints/convnext_tiny_1k_224_ema.pth \
    https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth  # 109 MB
```

Never `pip install -e .` — `setup.py` reads `requirements.txt`, which pins
`torch~=1.13` and would drag the env back to 2022. `PYTHONPATH=.` is enough.

### VideoReward (VideoAlign)

Upstream ships `environment.yaml`, a 133-package conda export. The installed
env matches it on every load-bearing pin — torch 2.3.1, torchvision 0.18.1,
peft 0.10.0, trl 0.8.6, rich 13.7.1, numpy 1.26.4, decord 0.6.0 — with two
deliberate deviations:

- **`transformers==4.50.0`, not the pinned 4.45.2.** Upstream issues #15 and
  #31 report `load_state_dict` failing under 4.45.2 with an extra `.model`
  prefix in the keys; the maintainer prescribes 4.50.0.
- **`bitsandbytes` and `deepspeed` omitted.** Training-only. `peft` imports
  bitsandbytes opportunistically and tolerates its absence. Installing
  *unpinned* bitsandbytes is actively harmful: current releases call
  `torch.library.register_fake`, which needs torch>=2.4, and it crashes on
  import under torch 2.3.1. The pinned 0.43.1 would be fine if you need it.

```bash
git clone https://github.com/KwaiVGI/VideoAlign.git
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/bin/python transformers==4.50.0 accelerate==0.34.0 \
    peft==0.10.0 "trl==0.8.6" rich datasets decord==0.6.0 "numpy<2" pandas \
    opencv-python-headless av qwen-vl-utils tqdm
uv pip install --python .venv/bin/python \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
hf download KwaiVGI/VideoReward --local-dir checkpoints     # 5.03 GB
```

**Install torch with `--no-deps` if you ever repair this env.** A plain
`uv pip install trl datasets` silently upgraded torch to 2.13 while leaving
torchvision at 0.18.1, which surfaces much later as
`RuntimeError: operator torchvision::nms does not exist`.

flash-attn is not optional at 60 s. transformers' `VisionSdpaAttention` builds
an explicit `[1, seq, seq]` bool mask over every video patch, which disables
the flash backend: 60 s gives a 3.66 GB mask and the math fallback needs
~117 GB. `VisionFlashAttention2` uses `flash_attn_varlen_func` with no mask.

---

## Running

```bash
./scripts/run_extra_metrics.sh <video-root> <output-dir> [gpus] [metrics]

DOVER_ROOT=/path/to/DOVER VIDEOALIGN_ROOT=/path/to/VideoAlign \
./scripts/run_extra_metrics.sh \
    /path/to/local/main-table-30s \
    /path/to/outputs/main-table-30s \
    0,1,2,3 "dover nriqa videoreward"
```

Metrics run sequentially; shards run in parallel, one per GPU, and are merged
into `<output-dir>/<metric>.csv`. The merge warns on uneven per-group counts,
which is how a silently-dropped video shows up.

---

## Three bugs that were found and fixed. Do not undo them.

### 1. DOVER is non-deterministic, and the usual explanation is wrong

The known issue (upstream #29) is that `UnifiedFrameSampler` draws unseeded
random clip offsets. The documented fix is to keep clips under ~95 frames,
which this runner does (82-frame windows, via a sampler wrapper that offsets
indices instead of re-encoding).

That is necessary but **not sufficient**. After windowing, `aesthetic` was
bit-exact but `technical` still moved by ~5e-3 between identical runs — the
same order as the between-group differences being measured.

The temporal sampler is in fact already deterministic at 82 frames: its random
branch needs `tlength > fsize_t * frame_interval`, i.e. n > 192 for technical
(`fsize_t=32, fragments_t=3, interval=2`) and n > 96 for aesthetic
(`fsize_t=1, fragments_t=32, interval=2`). The real source is **spatial**:
`get_spatial_fragments` redraws the 7x7 fragment grid on every call, and the
aesthetic branch has no fragment sampling, which is why only technical moved.

`score_window()` therefore reseeds `random`/`numpy`/`torch` before every window.
Both branches are now bit-exact across repeats. Verify with
`--variance-check N` before trusting any number.

### 2. Scores must be mapped by name, not by index

`dover.yml` orders `sample_types` as `technical, aesthetic`, so `results[0]` is
**technical**. It is easy to assume the opposite, and a silent swap inverts both
conclusions. `score_window()` zips `views.keys()` with the model output.

The fusion constants are taken verbatim from `evaluate_one_video.py`, including
the sign: the aesthetic term is `(results[1] + 0.08285)`, a plus.

### 3. Unbounded thread pools starve the GPUs

These runners are CPU-bound on video decoding. Left alone every library sizes
its pool to the full core count, so 4 shards on 96 cores spawn ~190 threads
each: 760 threads, load average ~150, **all four GPUs at 0%**, and DOVER
running at ~16 s/video instead of 2.75 s/video alone.

`metric_common._cap_threads()` sets `OMP/MKL/OPENBLAS/NUMEXPR/VECLIB` before
numpy imports, `apply_torch_thread_cap()` handles torch and cv2, and
`run_dover.cap_dover_decode_threads()` rebinds `VideoReader` inside
`dover.datasets.dover_datasets` — patching `decord.VideoReader` is too late,
because that module already did `from decord import VideoReader`.
`run_extra_metrics.sh` exports `NUM_SHARDS`; override with `METRIC_THREADS`.

Measured effect: load average 149 -> 7, and roughly a 10x speedup.

---

## Reporting caveats

- **VideoReward scores are unbounded and unnormalised by default.** The
  maintainer states only `r_chosen - r_rejected` is meaningful, and the shipped
  z-norm constants were fit on 3-6 s clips. Report per-prompt paired
  differences and win-rate, never absolute values. `--normalize` exists but
  applies constants that do not transfer.
- **VideoReward MQ is not a `motion_smoothness` proxy.** At the trained
  `fps=2.0` on 16 fps source, consecutive sampled frames are 0.5 s apart, so
  the model never sees an adjacent frame pair.
- **TA is VideoReward's weakest head** (VideoGen-RewardBench 53.80 with ties vs
  VQ 59.68). Lead with VQ.
- **Human-preference validity at 30-60 s is an extrapolation for all three.**
  DOVER trained on 8-10 s UGC, VideoReward on 3-6 s, the pyiqa panel on still
  photos. Windowing keeps each forward pass near the training distribution;
  the aggregate over windows is still an extrapolation.
- **The drift statistics are the novel contribution here.** `*_drift` (panel),
  `*_slope` (DOVER, VideoReward) measure quality as a function of position in a
  long clip, which VBench-Long's per-clip aggregation cannot express.
