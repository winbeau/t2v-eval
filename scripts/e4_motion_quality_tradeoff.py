#!/usr/bin/env python3
"""E4 -- is the quality drop the price of the motion gain, or the metric's shadow?

On the Causal Forcing arm the paper's Table 1 shows Dynamic Degree rising sharply
while Motion Smoothness and Imaging Quality fall. Two readings survive that table:

  (H1) the method genuinely trades fidelity for motion;
  (H2) Motion Smoothness is partly a motion detector in disguise -- a near-static
       video interpolates perfectly and scores high -- so some of the drop is a
       property of the metric, not of the frames.

Every current rebuttal draft states H2 as an *unverified* hypothesis and commits
to not using it until this script runs. H2 predicts a negative paired
correlation between the per-prompt Dynamic Degree change and the Motion
Smoothness change, and a negative cross-sectional correlation between the two
inside each arm on its own. H1 alone predicts neither.

Reads the CSV from `vbench_to_paired_csv.py`. numpy/pandas only.

Usage:
    python scripts/e4_motion_quality_tradeoff.py \
        --csv outputs/main-table-30s/vbench.csv \
        --baseline causal-forcing-30s --treatment causal-forcing-pyramid-30s \
        --out outputs/main-table-30s/e4_tradeoff
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MOTION = "dynamic_degree"
DEFAULT_QUALITY = [
    "motion_smoothness",
    "imaging_quality",
    "aesthetic_quality",
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
]
BOOTSTRAP = 10000
RNG_SEED = 0


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared. Spearman is Pearson on these."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(rankdata(a), rankdata(b))


def boot_ci(a: np.ndarray, b: np.ndarray, fn, n: int = BOOTSTRAP) -> tuple[float, float]:
    """Percentile bootstrap over prompts -- the unit the paired design resamples."""
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, a.size, size=(n, a.size))
    vals = np.array([fn(a[i], b[i]) for i in idx])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilcoxon_p(d: np.ndarray) -> float:
    """Two-sided signed-rank p, normal approximation with tie correction."""
    from math import erfc, sqrt

    d = d[d != 0]
    n = d.size
    if n < 10:
        return float("nan")
    r = rankdata(np.abs(d))
    w_plus = r[d > 0].sum()
    mu = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    tie = (counts**3 - counts).sum()
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    if var <= 0:
        return float("nan")
    z = (w_plus - mu) / sqrt(var)
    return float(erfc(abs(z) / sqrt(2.0)))


def _cross_sectional(b: np.ndarray, t: np.ndarray, dd_b: np.ndarray, dd_t: np.ndarray) -> dict:
    out = {}
    for tag, vals, motion in (("baseline", b, dd_b), ("treatment", t, dd_t)):
        r = spearman(vals, motion)
        lo, hi = boot_ci(vals, motion, spearman)
        out[tag] = {
            "spearman": round(r, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--quality", nargs="*", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    base = df[df.group == args.baseline].set_index("video_id").drop(columns=["group"])
    treat = df[df.group == args.treatment].set_index("video_id").drop(columns=["group"])
    if base.empty or treat.empty:
        raise SystemExit(f"missing arm: found groups {sorted(df.group.unique())}")

    shared = sorted(set(base.index) & set(treat.index))
    dims = [
        c for c in (args.quality or DEFAULT_QUALITY) if c in base.columns and c in treat.columns
    ]
    if MOTION not in base.columns or MOTION not in treat.columns:
        raise SystemExit(f"{MOTION} missing from one arm; cannot run E4")
    print(f"{len(shared)} paired prompts; quality dims present: {dims}\n")

    d_motion = (treat.loc[shared, MOTION] - base.loc[shared, MOTION]).to_numpy(float)
    report: dict = {
        "baseline": args.baseline,
        "treatment": args.treatment,
        "n_prompts": len(shared),
        "dynamic_degree": {
            "baseline_mean": round(float(base.loc[shared, MOTION].mean()), 6),
            "treatment_mean": round(float(treat.loc[shared, MOTION].mean()), 6),
            "mean_delta": round(float(d_motion.mean()), 6),
            "n_increased": int((d_motion > 0).sum()),
            "n_decreased": int((d_motion < 0).sum()),
            "n_unchanged": int((d_motion == 0).sum()),
        },
        "dims": {},
    }
    dd = report["dynamic_degree"]
    print(
        f"Dynamic Degree  {dd['baseline_mean']:.4f} -> {dd['treatment_mean']:.4f} "
        f"(mean delta {dd['mean_delta']:+.4f}; up on {dd['n_increased']}, "
        f"down on {dd['n_decreased']}, unchanged on {dd['n_unchanged']} prompts)\n"
    )

    for dim in dims:
        b = base.loc[shared, dim].to_numpy(float)
        t = treat.loc[shared, dim].to_numpy(float)
        d = t - b

        pr = pearson(d_motion, d)
        sr = spearman(d_motion, d)
        pr_lo, pr_hi = boot_ci(d_motion, d, pearson)

        entry = {
            "baseline_mean": round(float(b.mean()), 6),
            "treatment_mean": round(float(t.mean()), 6),
            "mean_delta": round(float(d.mean()), 6),
            "win_rate": round(float((d > 0).mean()), 4),
            "wilcoxon_p": float(f"{wilcoxon_p(d):.3e}"),
            # H2's paired prediction: prompts whose motion rose most should be
            # the ones whose smoothness fell most.
            "paired_corr_with_delta_motion": {
                "pearson": round(pr, 4),
                "pearson_ci95": [round(pr_lo, 4), round(pr_hi, 4)],
                "spearman": round(sr, 4),
            },
            # H2's cross-sectional prediction, which needs no intervention at
            # all: inside one arm, more motion should already mean lower score.
            # The CI decides which dimensions H2 can speak to -- a drop on a
            # dimension whose interval spans zero is not explained by motion.
            "cross_sectional_corr_with_motion": _cross_sectional(
                b,
                t,
                base.loc[shared, MOTION].to_numpy(float),
                treat.loc[shared, MOTION].to_numpy(float),
            ),
        }

        # Stratify by how much the motion moved. If the quality loss is confined
        # to the prompts where motion jumped, that is H2's signature; if it is
        # flat across strata, the loss is not motion-driven.
        order = np.argsort(d_motion)
        thirds = np.array_split(order, 3)
        entry["by_delta_motion_tercile"] = [
            {
                "delta_motion_mean": round(float(d_motion[part].mean()), 4),
                "delta_quality_mean": round(float(d[part].mean()), 6),
                "n": int(part.size),
            }
            for part in thirds
        ]
        report["dims"][dim] = entry

        print(f"== {dim}")
        print(
            f"   {entry['baseline_mean']:.4f} -> {entry['treatment_mean']:.4f} "
            f"(delta {entry['mean_delta']:+.4f}, win {entry['win_rate']:.1%}, "
            f"Wilcoxon p={entry['wilcoxon_p']:.3e})"
        )
        print(
            f"   corr(delta DD, delta {dim}): Pearson {pr:+.4f} "
            f"[{pr_lo:+.4f}, {pr_hi:+.4f}]   Spearman {sr:+.4f}"
        )
        cs = entry["cross_sectional_corr_with_motion"]
        for tag in ("baseline", "treatment"):
            c = cs[tag]
            mark = "  <-- CI excludes 0" if c["excludes_zero"] else ""
            print(
                f"   within-arm Spearman vs DD ({tag:9s}): {c['spearman']:+.4f} "
                f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]{mark}"
            )
        terc = entry["by_delta_motion_tercile"]
        print(
            "   by delta-DD tercile:  "
            + "   ".join(
                f"dDD={x['delta_motion_mean']:+.3f} -> d{dim[:4]}={x['delta_quality_mean']:+.4f}"
                for x in terc
            )
        )
        print()

    args.out.mkdir(parents=True, exist_ok=True)
    pairs = pd.DataFrame({"video_id": shared, f"delta_{MOTION}": d_motion})
    for dim in dims:
        pairs[f"delta_{dim}"] = (treat.loc[shared, dim] - base.loc[shared, dim]).to_numpy(float)
    pairs.to_csv(args.out / "paired_deltas.csv", index=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}/report.json and paired_deltas.csv")


if __name__ == "__main__":
    main()
