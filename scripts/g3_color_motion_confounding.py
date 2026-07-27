#!/usr/bin/env python3
"""G3: test whether paired motion changes track paired colour-drift changes.

The colour metric rewards frozen videos, so the G3 colour result must be read next
to VBench Dynamic Degree. This script joins both endpoints by prompt and asks the
narrow confounding question: are prompts with a larger Pyramid-minus-baseline
motion change also the prompts with a larger colour-drift change?

The original eight-row colour comparison remains its own Wilcoxon-Holm family.
Dynamic Degree is one pre-specified freeze-guard endpoint. Five colour endpoints
are tested with Pearson and Spearman correlations. The script reports separate
five-test Holm families and a conservative combined ten-test sensitivity; neither
family is merged into the original colour comparison.

Usage:
    python scripts/g3_color_motion_confounding.py \
        --vbench outputs/g3-rcm-30s/vbench.csv \
        --color outputs/g3-rcm-30s-color-only/color_drift.csv \
        --baseline rcm-baseline --treatment rcm-pyramid \
        --out outputs/g3-rcm-30s/color_motion
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MOTION = "dynamic_degree"
COLOR_MAGNITUDES = [
    "sat_drift_abs",
    "lum_drift_abs",
    "hue_drift_abs",
    "deltae_final",
    "deltae_auc",
]
BOOTSTRAP = 10000
RNG_SEED = 0


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction."""
    order = np.argsort(pvals)
    adjusted = np.empty(len(pvals), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(stats.rankdata(a), stats.rankdata(b))


def bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray | None,
    fn: Callable[..., float],
    indices: np.ndarray,
) -> tuple[float, float]:
    if b is None:
        values = np.array([fn(a[idx]) for idx in indices])
    else:
        values = np.array([fn(a[idx], b[idx]) for idx in indices])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def load_arm_pair(
    path: Path,
    columns: list[str],
    baseline: str,
    treatment: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    required = {"group", "video_id", *columns}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")

    df = df[df["group"].isin([baseline, treatment])].copy()
    if df.duplicated(["group", "video_id"]).any():
        raise SystemExit(f"{path}: duplicate (group, video_id)")

    base = df[df["group"] == baseline].set_index("video_id")[columns].sort_index()
    treat = df[df["group"] == treatment].set_index("video_id")[columns].sort_index()
    if base.empty or treat.empty:
        raise SystemExit(f"{path}: missing baseline or treatment arm")
    if not base.index.equals(treat.index):
        only_base = sorted(set(base.index) - set(treat.index))[:10]
        only_treat = sorted(set(treat.index) - set(base.index))[:10]
        raise SystemExit(
            f"{path}: unpaired IDs; baseline-only={only_base}, treatment-only={only_treat}"
        )
    if base.isna().any().any() or treat.isna().any().any():
        raise SystemExit(f"{path}: NaN values in requested columns")
    return base, treat


def correlation_row(
    metric: str,
    delta_motion: np.ndarray,
    delta_color: np.ndarray,
    indices: np.ndarray,
) -> dict[str, float | str | bool]:
    pr = pearson(delta_motion, delta_color)
    sr = spearman(delta_motion, delta_color)
    pr_lo, pr_hi = bootstrap_ci(delta_motion, delta_color, pearson, indices)
    sr_lo, sr_hi = bootstrap_ci(delta_motion, delta_color, spearman, indices)
    pearson_p = float(stats.pearsonr(delta_motion, delta_color).pvalue)
    spearman_p = float(stats.spearmanr(delta_motion, delta_color).pvalue)
    return {
        "metric": metric,
        "pearson": pr,
        "pearson_ci95_lo": pr_lo,
        "pearson_ci95_hi": pr_hi,
        "pearson_p": pearson_p,
        "spearman": sr,
        "spearman_ci95_lo": sr_lo,
        "spearman_ci95_hi": sr_hi,
        "spearman_p": spearman_p,
        "pearson_ci_excludes_zero": bool(np.isfinite(pr_lo) and pr_lo * pr_hi > 0),
        "spearman_ci_excludes_zero": bool(np.isfinite(sr_lo) and sr_lo * sr_hi > 0),
    }


def strata_rows(joined: pd.DataFrame) -> list[dict[str, float | int | str]]:
    delta_motion = joined[f"delta_{MOTION}"].to_numpy(float)
    order = np.argsort(delta_motion, kind="mergesort")
    rows: list[dict[str, float | int | str]] = []

    # Equal-count rank strata are deterministic, but Dynamic Degree is discrete,
    # so a tie can cross a boundary. The exact min/max are emitted to make that
    # limitation visible rather than pretending the strata are value-separated.
    for label, idx in zip(("low", "middle", "high"), np.array_split(order, 3), strict=True):
        for metric in COLOR_MAGNITUDES:
            values = joined[f"delta_{metric}"].to_numpy(float)[idx]
            rows.append(
                {
                    "stratification": "rank_balanced_tercile",
                    "stratum": label,
                    "metric": metric,
                    "n": int(idx.size),
                    "delta_motion_min": float(delta_motion[idx].min()),
                    "delta_motion_mean": float(delta_motion[idx].mean()),
                    "delta_motion_max": float(delta_motion[idx].max()),
                    "delta_color_mean": float(values.mean()),
                    "delta_color_median": float(np.median(values)),
                }
            )

    for label, mask in (
        ("decreased", delta_motion < 0),
        ("unchanged", delta_motion == 0),
        ("increased", delta_motion > 0),
    ):
        for metric in COLOR_MAGNITUDES:
            values = joined.loc[mask, f"delta_{metric}"].to_numpy(float)
            rows.append(
                {
                    "stratification": "delta_motion_sign",
                    "stratum": label,
                    "metric": metric,
                    "n": int(mask.sum()),
                    "delta_motion_min": float(delta_motion[mask].min()),
                    "delta_motion_mean": float(delta_motion[mask].mean()),
                    "delta_motion_max": float(delta_motion[mask].max()),
                    "delta_color_mean": float(values.mean()),
                    "delta_color_median": float(np.median(values)),
                }
            )
    return rows


def non_increased_motion_rows(joined: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc sensitivity among prompts whose Dynamic Degree did not increase."""
    mask = joined[f"delta_{MOTION}"] <= 0
    n = int(mask.sum())
    rng = np.random.default_rng(RNG_SEED)
    indices = rng.integers(0, n, size=(BOOTSTRAP, n))
    rows: list[dict[str, float | int | str]] = []
    pvals: list[float] = []
    for metric in COLOR_MAGNITUDES:
        values = joined.loc[mask, f"delta_{metric}"].to_numpy(float)
        lo, hi = bootstrap_ci(values, None, np.mean, indices)
        try:
            p = float(stats.wilcoxon(values).pvalue)
        except ValueError:
            p = 1.0
        pvals.append(p)
        rows.append(
            {
                "metric": metric,
                "n": n,
                "mean_delta": float(values.mean()),
                "median_delta": float(np.median(values)),
                "mean_delta_ci95_lo": lo,
                "mean_delta_ci95_hi": hi,
                "n_treatment_worse": int((values > 0).sum()),
                "n_treatment_better": int((values < 0).sum()),
                "n_equal": int((values == 0).sum()),
                "wilcoxon_p": p,
            }
        )
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm(pvals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--vbench", type=Path, required=True)
    ap.add_argument("--color", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    motion_base, motion_treat = load_arm_pair(args.vbench, [MOTION], args.baseline, args.treatment)
    color_base, color_treat = load_arm_pair(
        args.color, COLOR_MAGNITUDES, args.baseline, args.treatment
    )
    if not motion_base.index.equals(color_base.index):
        raise SystemExit("VBench and colour files do not cover the same prompt IDs")

    joined = pd.DataFrame({"video_id": motion_base.index})
    joined[f"{MOTION}_baseline"] = motion_base[MOTION].to_numpy(float)
    joined[f"{MOTION}_treatment"] = motion_treat[MOTION].to_numpy(float)
    joined[f"delta_{MOTION}"] = motion_treat[MOTION].to_numpy(float) - motion_base[MOTION].to_numpy(
        float
    )
    for metric in COLOR_MAGNITUDES:
        joined[f"{metric}_baseline"] = color_base[metric].to_numpy(float)
        joined[f"{metric}_treatment"] = color_treat[metric].to_numpy(float)
        joined[f"delta_{metric}"] = color_treat[metric].to_numpy(float) - color_base[
            metric
        ].to_numpy(float)

    n = len(joined)
    rng = np.random.default_rng(RNG_SEED)
    indices = rng.integers(0, n, size=(BOOTSTRAP, n))
    delta_motion = joined[f"delta_{MOTION}"].to_numpy(float)
    dd_lo, dd_hi = bootstrap_ci(delta_motion, None, np.mean, indices)
    try:
        dd_p = float(stats.wilcoxon(delta_motion).pvalue)
    except ValueError:
        dd_p = 1.0

    correlations = pd.DataFrame(
        [
            correlation_row(
                metric,
                delta_motion,
                joined[f"delta_{metric}"].to_numpy(float),
                indices,
            )
            for metric in COLOR_MAGNITUDES
        ]
    )
    correlations["pearson_p_holm"] = holm(correlations["pearson_p"].tolist())
    correlations["spearman_p_holm"] = holm(correlations["spearman_p"].tolist())
    combined_holm = holm(correlations["pearson_p"].tolist() + correlations["spearman_p"].tolist())
    correlations["pearson_p_holm_combined_10"] = combined_holm[: len(COLOR_MAGNITUDES)]
    correlations["spearman_p_holm_combined_10"] = combined_holm[len(COLOR_MAGNITUDES) :]

    strata = pd.DataFrame(strata_rows(joined))
    non_increased = non_increased_motion_rows(joined)
    dynamic_degree = {
        "baseline_mean": float(joined[f"{MOTION}_baseline"].mean()),
        "treatment_mean": float(joined[f"{MOTION}_treatment"].mean()),
        "mean_delta": float(delta_motion.mean()),
        "mean_delta_ci95": [dd_lo, dd_hi],
        "median_delta": float(np.median(delta_motion)),
        "n_treatment_higher": int((delta_motion > 0).sum()),
        "n_treatment_lower": int((delta_motion < 0).sum()),
        "n_equal": int((delta_motion == 0).sum()),
        "fraction_treatment_higher_all_pairs": float((delta_motion > 0).mean()),
        "fraction_treatment_higher_non_tied": float(
            (delta_motion > 0).sum() / (delta_motion != 0).sum()
        ),
        "wilcoxon_p": dd_p,
    }
    report = {
        "baseline": args.baseline,
        "treatment": args.treatment,
        "n_prompts": n,
        "bootstrap_B": BOOTSTRAP,
        "bootstrap_seed": RNG_SEED,
        "dynamic_degree": dynamic_degree,
        "correlation_family": {
            "status": "exploratory",
            "separate_holm_family_size": len(COLOR_MAGNITUDES),
            "combined_sensitivity_family_size": 2 * len(COLOR_MAGNITUDES),
            "note": (
                "Pearson and Spearman receive separate five-test Holm corrections plus a "
                "conservative combined ten-test sensitivity. Neither is merged with the "
                "original eight colour-comparison p-values. Pointwise bootstrap intervals "
                "are not multiplicity-adjusted."
            ),
            "rows": correlations.to_dict(orient="records"),
        },
        "strata_note": (
            "Rank-balanced terciles have 43/43/42 prompts and may split tied Dynamic Degree "
            "deltas. Sign strata are also emitted because Dynamic Degree is quantized."
        ),
        "non_increased_motion_sensitivity": {
            "status": "post-hoc exploratory",
            "subset_rule": "delta_dynamic_degree <= 0",
            "holm_family_size": len(COLOR_MAGNITUDES),
            "note": (
                "This subset check asks whether adverse drift remains when observed Dynamic "
                "Degree did not increase. It is not a causal mediation analysis."
            ),
            "rows": non_increased.to_dict(orient="records"),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    joined.to_csv(args.out / "joined_deltas.csv", index=False)
    correlations.to_csv(args.out / "correlations.csv", index=False)
    strata.to_csv(args.out / "strata.csv", index=False)
    non_increased.to_csv(args.out / "non_increased_motion.csv", index=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    dd = dynamic_degree
    print(
        f"Dynamic Degree: {dd['baseline_mean']:.4f} -> {dd['treatment_mean']:.4f}; "
        f"delta {dd['mean_delta']:+.4f} [{dd_lo:+.4f}, {dd_hi:+.4f}], "
        f"Wilcoxon p={dd_p:.3e}; higher/lower/equal="
        f"{dd['n_treatment_higher']}/{dd['n_treatment_lower']}/{dd['n_equal']}"
    )
    print("\nCorrelation of paired delta Dynamic Degree with paired delta drift:")
    display = correlations[
        [
            "metric",
            "pearson",
            "pearson_ci95_lo",
            "pearson_ci95_hi",
            "pearson_p_holm",
            "pearson_p_holm_combined_10",
            "spearman",
            "spearman_ci95_lo",
            "spearman_ci95_hi",
            "spearman_p_holm",
            "spearman_p_holm_combined_10",
        ]
    ].copy()
    print(display.round(5).to_string(index=False))
    print("\nPost-hoc sensitivity where delta Dynamic Degree <= 0:")
    print(non_increased.round(5).to_string(index=False))
    print(
        f"\nwrote {args.out}/report.json, joined_deltas.csv, correlations.csv, "
        "strata.csv, non_increased_motion.csv"
    )


if __name__ == "__main__":
    main()
