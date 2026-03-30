#!/usr/bin/env python3
"""
Noise-Aware Evaluation — aggregate all benchmark results
=========================================================
Reads label-matrix CSVs produced by run_benchmark.py and computes
the full suite of clustering quality and noise-detection metrics.

Usage
-----
    python benchmark/evaluate.py --results results/

Output
------
results/summary_ARI.csv
results/summary_AMI.csv
results/summary_V.csv
results/summary_noise_F1.csv
results/overall_ranking.csv       ← mean scores + ranks across all 89 test cases
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Per-dataset metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(true_labels: np.ndarray,
                    predicted_labels: np.ndarray) -> dict:
    """
    Compute the full suite of metrics for one (true, predicted) pair.

    Alignment convention
    --------------------
    clustbench: 0 = noise, 1..k = clusters.
    SMST raw:  -1 = noise, 0..k-1 = clusters → shift to 1..k (-1 stays -1).
    """
    true_labels      = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    # Shift 0-based predicted clusters to 1-based
    pred = predicted_labels.copy()
    pred[pred >= 0] += 1

    true_noise    = (true_labels == 0)
    n_true_noise  = int(true_noise.sum())
    has_noise     = n_true_noise > 0
    assigned_mask = (predicted_labels != -1)
    n             = len(true_labels)
    n_non_noise   = int((~true_noise).sum())

    # Coverage (fraction of true non-noise points that received a label)
    coverage = (
        np.sum(assigned_mask & ~true_noise) / n_non_noise
        if n_non_noise > 0 else
        np.sum(assigned_mask) / n
    )

    # Standard metrics
    ari = adjusted_rand_score(true_labels, pred)
    ami = adjusted_mutual_info_score(true_labels, pred)

    pred_v = pred.copy()
    pred_v[pred_v == -1] = 0   # map predicted noise → true noise label
    v   = v_measure_score(true_labels, pred_v)
    hom = homogeneity_score(true_labels, pred_v)
    com = completeness_score(true_labels, pred_v)

    # Noise detection
    if has_noise:
        tp = int(np.sum((true_noise) & (predicted_labels == -1)))
        fp = int(np.sum((~true_noise) & (predicted_labels == -1)))
        fn = int(np.sum((true_noise) & (predicted_labels != -1)))
        tn = int(np.sum((~true_noise) & (predicted_labels != -1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        tp = fp = fn = 0
        tn = n
        prec = rec = f1 = np.nan

    n_clusters = len([x for x in np.unique(pred) if x != -1])

    return {
        "ARI":             round(ari, 4),
        "AMI":             round(ami, 4),
        "V":               round(v, 4),
        "Homogeneity":     round(hom, 4),
        "Completeness":    round(com, 4),
        "Coverage_%":      round(coverage * 100, 2),
        "Effective_V":     round(v * coverage, 4),
        "Noise_Precision": round(prec, 4) if not np.isnan(prec) else np.nan,
        "Noise_Recall":    round(rec,  4) if not np.isnan(rec)  else np.nan,
        "Noise_F1":        round(f1,   4) if not np.isnan(f1)   else np.nan,
        "N_Clusters":      n_clusters,
        "N_Assigned":      int(assigned_mask.sum()),
        "N_Total":         n,
        "N_True_Noise":    n_true_noise,
        "N_Pred_Noise":    tp + fp,
        "TP_Noise":        tp,
        "FP_Noise":        fp,
        "FN_Noise":        fn,
        "TN_Noise":        tn,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Aggregation
# ═══════════════════════════════════════════════════════════════════════════════

EXCLUDE_COLS = {"true_label", "sample_index", "id", "sample_id", "point_id"}


def aggregate(results_root: str):
    root = Path(results_root)
    files = sorted(root.rglob("*_results.csv"))

    if not files:
        print("No *_results.csv files found under", results_root)
        sys.exit(1)

    rows = []

    for fpath in files:
        df = pd.read_csv(fpath)
        if "true_label" not in df.columns:
            continue

        true_labels = df["true_label"].values
        algo_cols   = [c for c in df.columns if c not in EXCLUDE_COLS]

        for algo in algo_cols:
            m = compute_metrics(true_labels, df[algo].values)
            rows.append({
                "file":    fpath.stem,
                "battery": fpath.parent.name,
                "algorithm": algo,
                **m,
            })

    if not rows:
        print("No data found.")
        return

    long = pd.DataFrame(rows)

    # ── Per-metric wide tables ──────────────────────────────────────────────
    for metric in ("ARI", "AMI", "V", "Noise_F1", "Coverage_%"):
        wide = long.pivot_table(
            index="file", columns="algorithm", values=metric
        ).reset_index()
        wide.to_csv(root / f"summary_{metric.replace('%','Pct')}.csv",
                    index=False)
        print(f"  Saved summary_{metric}.csv  "
              f"({len(wide)} test cases × {len(wide.columns)-1} algorithms)")

    # ── Overall ranking table ───────────────────────────────────────────────
    ranking = (
        long.groupby("algorithm")[["ARI", "AMI", "V"]]
        .mean()
        .sort_values("ARI", ascending=False)
        .round(4)
    )
    ranking["Rank_ARI"] = ranking["ARI"].rank(ascending=False).astype(int)
    ranking["Rank_AMI"] = ranking["AMI"].rank(ascending=False).astype(int)
    ranking["Rank_V"]   = ranking["V"].rank(ascending=False).astype(int)

    # Win counts
    wins_ari = (
        long.groupby("file")
        .apply(lambda g: g.loc[g["ARI"].idxmax(), "algorithm"])
        .value_counts()
        .rename("Wins_ARI")
    )
    ranking = ranking.join(wins_ari, how="left").fillna(0)
    ranking["Wins_ARI"] = ranking["Wins_ARI"].astype(int)

    ranking.to_csv(root / "overall_ranking.csv")
    print(f"\n  Saved overall_ranking.csv")
    print("\n" + ranking[["ARI", "AMI", "V",
                           "Rank_ARI", "Wins_ARI"]].to_string())

    # ── Noise detection summary ─────────────────────────────────────────────
    noise_df = (
        long[long["N_True_Noise"] > 0]
        .groupby("algorithm")[["Noise_Precision", "Noise_Recall", "Noise_F1"]]
        .mean()
        .round(4)
        .sort_values("Noise_F1", ascending=False)
    )
    noise_df.to_csv(root / "summary_noise_detection.csv")
    print(f"\n  Saved summary_noise_detection.csv")
    print("\n" + noise_df.to_string())

    print("\n✓ Evaluation complete.")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark results and compute metrics."
    )
    parser.add_argument(
        "--results", default="results",
        help="Root directory containing battery sub-folders with *_results.csv"
    )
    args = parser.parse_args()
    aggregate(args.results)
