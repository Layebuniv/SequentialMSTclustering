#!/usr/bin/env python3
"""
Gagolewski v1.1 Benchmark Runner
=================================
Evaluates all algorithms on the Gagolewski clustering benchmark suite
and saves per-dataset label matrices and ARI / AMI / V-measure scores.

Usage (Google Colab or local)
------------------------------
    # Install dependencies first:
    #   pip install clustering-benchmarks
    #   git clone https://github.com/gagolews/clustering-data-v1.git

    python benchmark/run_benchmark.py

Output
------
results/<battery>/<dataset>_k<k>_results.csv   — label matrix
results/<battery>/<dataset>_k<k>_scores.csv    — ARI / AMI / V per algorithm

Reference
---------
Gagolewski, M. (2022). A Framework for Benchmarking Clustering Algorithms.
SoftwareX, 20, 101270.

Layeb, A. (2025). Sequential MST Forest Clustering with Student-t Adaptive
Stopping and Round-Robin Fair Growth. Submitted to Information Sciences.
"""

import os
import sys
import gc
import numpy as np
import pandas as pd

# ── Adjust path so script works from repo root ──────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import clustbench
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score,
)
from sklearn.cluster import (
    KMeans, SpectralClustering, AgglomerativeClustering,
)
from sklearn.mixture import GaussianMixture

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    from hdbscan import HDBSCAN   # pip install hdbscan

from smst.smst import SMST
from baselines.mst_baselines import LDPMST, MSTDC

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

DATA_PATH    = "clustering-data-v1"   # path to the cloned benchmark repo
RESULTS_PATH = "results"
MAX_N        = 99_999                 # skip datasets larger than this
SKIP_BATTERIES = {"h2mg", "g2mg", "mnist"}

# ─── Algorithm registry ────────────────────────────────────────────────────
# Each factory receives k (the ground-truth cluster count).
ALGORITHMS = {
    "SMST": lambda k: SMST(
        n_clusters=k,
        seed_strategy="dense_farthest",
        growth="student",
        growth_factor=4.0,
        alpha=0.01,
        k_neighbors=15,
        eta=1.5,
        assign_remaining=False,
    ),
    "HDBSCAN": lambda k: HDBSCAN(
        min_cluster_size=20,
        min_samples=10,
        metric="euclidean",
        cluster_selection_method="eom",
    ),
    "Spectral": lambda k: SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        n_neighbors=10,
        random_state=42,
    ),
    "GMM": lambda k: GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=42,
    ),
    "K-Means": lambda k: KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42,
    ),
    "Ward": lambda k: AgglomerativeClustering(
        n_clusters=k,
        linkage="ward",
    ),
    "MST": lambda k: AgglomerativeClustering(
        n_clusters=k,
        linkage="single",
    ),
    "LDPMST": lambda k: LDPMST(n_clusters=k, k=5),
    "MSTDC":  lambda k: MSTDC(omega=3.0),
}


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def run_algorithm(alg, X):
    """Return labels array or None on error."""
    if hasattr(alg, "fit_predict"):
        return np.asarray(alg.fit_predict(X))
    alg.fit(X)
    return np.asarray(alg.labels_)


def compute_scores(true_labels, pred_labels):
    """Return dict with ARI, AMI, V-measure."""
    # Align: shift non-noise predicted labels from 0-based to 1-based
    pred = pred_labels.copy()
    pred[pred >= 0] += 1
    return {
        "ARI": round(adjusted_rand_score(true_labels, pred), 4),
        "AMI": round(adjusted_mutual_info_score(true_labels, pred), 4),
        "V":   round(v_measure_score(true_labels, pred), 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main benchmark loop
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    batteries = sorted(
        set(clustbench.get_battery_names(path=DATA_PATH)) - SKIP_BATTERIES
    )

    for battery in batteries:
        out_dir = os.path.join(RESULTS_PATH, battery)
        os.makedirs(out_dir, exist_ok=True)

        for dataset in clustbench.get_dataset_names(battery, path=DATA_PATH):
            b = clustbench.load_dataset(battery, dataset, path=DATA_PATH)
            X = b.data
            n, d = X.shape

            print(f"\n{battery}/{dataset}  [n={n}, d={d}]", file=sys.stderr)

            if n > MAX_N:
                print("  skipped (n > MAX_N)", file=sys.stderr)
                continue

            ks = [
                int(k) for k in np.unique(b.n_clusters)
                if not os.path.exists(
                    os.path.join(out_dir, f"{dataset}_k{k}_scores.csv")
                )
            ]
            if not ks:
                print("  skipped (all done)", file=sys.stderr)
                continue

            print(f"  k = {ks}", file=sys.stderr)

            # Run all algorithms for each k
            all_labels = {}   # {alg_name: {k: labels}}
            for alg_name, factory in ALGORITHMS.items():
                print(f"  {alg_name} ... ", end="", file=sys.stderr)
                sys.stderr.flush()
                gc.collect()
                alg_k = {}
                for k in ks:
                    try:
                        alg = factory(k)
                        alg_k[k] = run_algorithm(alg, X)
                    except Exception as e:
                        print(f"\n    ERROR [{alg_name}, k={k}]: {e}",
                              file=sys.stderr)
                        alg_k[k] = None
                all_labels[alg_name] = alg_k
                print("ok", file=sys.stderr)

            # Save results per k
            for k in ks:
                # Resolve ground-truth labels for this k
                if isinstance(b.labels, (list, tuple)):
                    kidx = list(b.n_clusters).index(k)
                    true_labels = np.asarray(b.labels[kidx])
                else:
                    true_labels = np.asarray(b.labels)

                label_dict = {"true_label": true_labels,
                              "sample_index": np.arange(n)}
                score_rows = []

                for alg_name in ALGORITHMS:
                    pred = all_labels[alg_name].get(k)
                    if pred is None:
                        continue
                    label_dict[alg_name] = pred
                    scores = compute_scores(true_labels, pred)
                    score_rows.append({"battery": battery, "dataset": dataset,
                                       "k": k, "algorithm": alg_name,
                                       **scores})

                # Label matrix
                pd.DataFrame(label_dict).to_csv(
                    os.path.join(out_dir, f"{dataset}_k{k}_results.csv"),
                    index=False,
                )
                # Score table
                pd.DataFrame(score_rows).to_csv(
                    os.path.join(out_dir, f"{dataset}_k{k}_scores.csv"),
                    index=False,
                )

    print("\n\nALL BENCHMARKS COMPLETED.", file=sys.stderr)


if __name__ == "__main__":
    main()
