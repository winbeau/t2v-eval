#!/usr/bin/env python3
"""
compare_groups.py
Turn the extra-metric CSVs into the two tables a rebuttal actually needs:

  1. group means +- std, for every metric, joined across metric files
  2. per-prompt PAIRED comparison of one group against a baseline:
     mean difference, win-rate, Wilcoxon signed-rank p, Holm-corrected p

Group means alone are not evidence. All 16 main-table groups are generated
from the same 128 MovieGen prompts, so every comparison here is naturally
paired by `video_id` -- and a paired test on 128 prompts is far stronger than
comparing two means with overlapping standard deviations.

Usage:
    # everything in one output dir, ours vs its base
    python scripts/compare_groups.py \
        --results outputs/main-table-30s \
        --baseline self-forcing-30s --treatment pyramid-forcing-30s

    # the Causal-Forcing arm
    python scripts/compare_groups.py \
        --results outputs/main-table-30s \
        --baseline causal-forcing-30s --treatment causal-forcing-pyramid-30s

    # just the group-mean table
    python scripts/compare_groups.py --results outputs/main-table-30s --means-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# metric file -> the columns worth reporting, in display order.
METRIC_COLUMNS: dict[str, list[str]] = {
    "dover": [
        "dover_technical",
        "dover_aesthetic",
        "dover_overall",
        "dover_technical_slope",
        "dover_aesthetic_slope",
    ],
    "nriqa_panel": [
        "maniqa",
        "topiq_nr-flive",
        "arniqa-kadid",
        "clipiqa+",
        "maniqa_drift",
        "topiq_nr-flive_drift",
        "arniqa-kadid_drift",
        "clipiqa+_drift",
    ],
    "videoreward": ["VQ", "MQ", "TA", "Overall", "VQ_slope", "MQ_slope", "TA_slope"],
    # VBench's own per-prompt scores, via scripts/vbench_to_paired_csv.py. These
    # are not independent evidence -- they are the paper's metric -- but running
    # them through the same paired pipeline turns Table 1's single-run means into
    # per-prompt paired tests.
    #
    # These are NOT error bars on the printed Table 1 numbers. Table 1's three 30s
    # Self-arm rows (Self Forcing / + Deep Forcing / + Pyramid Forcing) are means
    # over the FIRST 32 of the 128 prompts; every other row is the full 128. On
    # top of that, the HF-published `pyramid-forcing-30s` videos are a different
    # run (`pyramid-forcing-best10-30s`) from the one behind Table 1's 30s
    # + Pyramid row. See docs/004-benchmark.md section 5.6. Report this as its own
    # 128-prompt protocol, not as a confidence interval on a printed number.
    #
    # dynamic_degree needs care: it is a per-clip BINARY, so the per-video score
    # is k/16 and 49 of 128 prompts tie exactly. Its win-rate is not comparable to
    # the continuous dimensions'; read the mean difference instead.
    "vbench": [
        "dynamic_degree",
        "motion_smoothness",
        "imaging_quality",
        "aesthetic_quality",
        "subject_consistency",
        "background_consistency",
        "temporal_flickering",
        "overall_consistency",
    ],
    "color_drift": [
        # Signed columns say which way the palette moved. They are diagnostics,
        # not quality scores: -0.2 saturation drift is not "better" than +0.1.
        "sat_drift",
        "lum_drift",
        "hue_drift",
        # Magnitudes have the direction needed for paired win rates.
        "sat_drift_abs",
        "lum_drift_abs",
        "hue_drift_abs",
        "deltae_final",
        "deltae_auc",
    ],
}

LOWER_IS_BETTER = {
    "sat_drift_abs",
    "lum_drift_abs",
    "hue_drift_abs",
    "deltae_final",
    "deltae_auc",
}
DIRECTIONLESS = {"sat_drift", "lum_drift", "hue_drift"}

# Which VBench dimension each metric speaks to. Printed with the table so the
# claim and the evidence never drift apart in the write-up.
CORROBORATES: dict[str, str] = {
    "dover_technical": "imaging_quality",
    "dover_aesthetic": "aesthetic_quality",
    "dover_overall": "imaging+aesthetic (fused)",
    "maniqa": "imaging_quality",
    "topiq_nr-flive": "imaging_quality",
    "arniqa-kadid": "imaging_quality",
    "clipiqa+": "imaging_quality",
    "VQ": "imaging_quality / aesthetic_quality",
    "TA": "overall_consistency",
    "MQ": "NOT motion_smoothness (fps=2 never sees adjacent frames)",
    "dynamic_degree": "VBench itself (per-prompt, not independent)",
    "motion_smoothness": "VBench itself (per-prompt, not independent)",
    "imaging_quality": "VBench itself (per-prompt, not independent)",
    "aesthetic_quality": "VBench itself (per-prompt, not independent)",
    "subject_consistency": "VBench itself (per-prompt, not independent)",
    "background_consistency": "VBench itself (per-prompt, not independent)",
    "temporal_flickering": "VBench itself (per-prompt, not independent)",
    "overall_consistency": "VBench itself (per-prompt, not independent)",
    "sat_drift": "colour drift direction (signed diagnostic)",
    "lum_drift": "exposure drift direction (signed diagnostic)",
    "hue_drift": "hue drift direction (signed diagnostic)",
    "sat_drift_abs": "colour saturation stability",
    "lum_drift_abs": "exposure stability",
    "hue_drift_abs": "hue stability",
    "deltae_final": "late-clip sampled-frame mean-colour stability",
    "deltae_auc": "whole-clip global mean-colour stability",
}


def load_results(results_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Outer-join every metric CSV present on (group, video_id)."""
    merged: pd.DataFrame | None = None
    cols: list[str] = []
    for name, wanted in METRIC_COLUMNS.items():
        path = results_dir / f"{name}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        keep = ["group", "video_id"] + [c for c in wanted if c in df.columns]
        df = df[keep]
        cols.extend(c for c in keep if c not in ("group", "video_id"))
        merged = df if merged is None else merged.merge(df, on=["group", "video_id"], how="outer")
        print(f"loaded {path.name}: {len(df)} rows, {len(keep) - 2} metrics")
    if merged is None:
        raise SystemExit(f"no metric CSVs found under {results_dir}")
    return merged, cols


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down. Reporting 5-20 metrics from one experiment
    without a correction is how a rebuttal invites a methods objection."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def group_means(df: pd.DataFrame, cols: list[str], order: list[str] | None) -> pd.DataFrame:
    present = [c for c in cols if c in df.columns]
    table = df.groupby("group")[present].agg(["mean", "std"])
    if order:
        table = table.reindex([g for g in order if g in table.index])
    return table


def paired(df: pd.DataFrame, cols: list[str], baseline: str, treatment: str) -> pd.DataFrame:
    from scipy import stats

    groups = set(df["group"].unique())
    for g in (baseline, treatment):
        if g not in groups:
            raise SystemExit(f"group {g!r} not in results; available: {sorted(groups)}")

    b = df[df.group == baseline].set_index("video_id")
    t = df[df.group == treatment].set_index("video_id")
    common = b.index.intersection(t.index)
    if len(common) == 0:
        raise SystemExit("no shared video_id between the two groups")

    rows, pvals = [], []
    for c in cols:
        if c not in df.columns:
            continue
        diff = (t.loc[common, c] - b.loc[common, c]).dropna()
        if diff.empty:
            continue
        n = int(diff.size)
        if c in LOWER_IS_BETTER:
            direction = "lower"
            win_rate = float((diff < 0).sum() / n)
        elif c in DIRECTIONLESS:
            direction = "signed"
            win_rate = float("nan")
        else:
            direction = "higher"
            win_rate = float((diff > 0).sum() / n)
        try:
            p = float(stats.wilcoxon(diff).pvalue)
        except ValueError:  # all-zero differences
            p = 1.0
        pvals.append(p)
        rows.append(
            {
                "metric": c,
                "corroborates": CORROBORATES.get(c, ""),
                "direction": direction,
                "baseline": float(b.loc[common, c].mean()),
                "treatment": float(t.loc[common, c].mean()),
                "mean_diff": float(diff.mean()),
                "win_rate": win_rate,
                "n": n,
                "p_wilcoxon": p,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(pvals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results",
        required=True,
        help="directory holding dover.csv / nriqa_panel.csv / videoreward.csv",
    )
    ap.add_argument("--baseline", default=None, help="group to compare against")
    ap.add_argument("--treatment", default=None, help="group under test")
    ap.add_argument("--means-only", action="store_true", help="skip the paired comparison")
    ap.add_argument("--order", nargs="*", default=None, help="row order for the means table")
    ap.add_argument("--out", default=None, help="write the paired table to this CSV")
    args = ap.parse_args()

    results_dir = Path(args.results)
    df, cols = load_results(results_dir)

    print(f"\n{'=' * 78}\nGROUP MEANS +- STD\n{'=' * 78}")
    print(group_means(df, cols, args.order).round(5).to_string())

    if args.means_only:
        return
    if not (args.baseline and args.treatment):
        print("\n(pass --baseline and --treatment for the paired table)")
        return

    table = paired(df, cols, args.baseline, args.treatment)
    print(f"\n{'=' * 78}")
    print(f"PAIRED: {args.treatment} vs {args.baseline}  (n={int(table['n'].max())} prompts)")
    print(f"{'=' * 78}")
    show = table.copy()
    show["win_rate"] = show["win_rate"].map(lambda v: "--" if pd.isna(v) else f"{v * 100:.1f}%")
    show["p_wilcoxon"] = show["p_wilcoxon"].map(lambda v: f"{v:.2e}")
    show["p_holm"] = show["p_holm"].map(lambda v: f"{v:.2e}")
    for c in ("baseline", "treatment", "mean_diff"):
        show[c] = show[c].round(5)
    print(show.drop(columns=["n"]).to_string(index=False))

    print(
        "\nReminders before any of this goes in the paper:\n"
        "  - report these next to VBench dynamic_degree; a frozen clip scores\n"
        "    HIGHER on every IQA-family metric here\n"
        "  - the colour-drift signed rows diagnose direction; their win rate is\n"
        "    deliberately '--'. Use *_abs / deltae_* for lower-is-better wins\n"
        "  - the *_slope / *_drift rows are the long-video story and are the\n"
        "    part VBench-Long structurally cannot produce\n"
        "  - VideoReward VQ/MQ/TA are unnormalised; only differences are meaningful\n"
        "  - external metrics here do not corroborate subject/background\n"
        "    consistency, motion_smoothness or temporal_flickering"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
