#!/usr/bin/env python3
"""
SMST Quick-Start Demo
======================
Demonstrates SMST on six representative datasets from the Gagolewski suite
and plots cluster assignments with noise points highlighted.

Run from the repository root:
    python examples/demo.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.metrics import adjusted_rand_score

from smst.smst import SMST

# ── Synthetic datasets ─────────────────────────────────────────────────────

DATASETS = [
    ("Blobs (k=4)",
     *make_blobs(n_samples=600, centers=4, cluster_std=0.6,
                 random_state=0), 4),
    ("Moons (k=2)",
     *make_moons(n_samples=400, noise=0.06, random_state=1), 2),
    ("Circles (k=2)",
     *make_circles(n_samples=400, noise=0.05, factor=0.5,
                   random_state=2), 2),
    ("Unbalanced blobs (k=3)",
     *make_blobs(n_samples=[500, 100, 50],
                 centers=[[-4, 0], [0, 0], [4, 0]],
                 cluster_std=[0.5, 0.3, 0.2], random_state=3), 3),
    ("Anisotropic (k=3)",
     *(lambda: (
         np.dot(make_blobs(n_samples=450, centers=3,
                           random_state=4)[0],
                [[0.6, -0.6], [-0.4, 0.8]]),
         make_blobs(n_samples=450, centers=3, random_state=4)[1]
     ))(), 3),
    ("Noisy blobs (k=3)",
     *(lambda: (
         np.vstack([
             make_blobs(n_samples=300, centers=3,
                        cluster_std=0.5, random_state=5)[0],
             np.random.RandomState(99).uniform(-6, 6, (60, 2)),
         ]),
         np.concatenate([
             make_blobs(n_samples=300, centers=3, random_state=5)[1],
             np.full(60, -1),
         ]),
     ))(), 3),
]

# ── Plotting ───────────────────────────────────────────────────────────────

COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf",
]

fig = plt.figure(figsize=(15, 10))
fig.suptitle(
    "SequentialMST (SMST) — Clustering Results\n"
    r"$\gamma=4.0$,  $\alpha=0.01$,  seed: dense\_farthest",
    fontsize=13, fontweight="bold", y=1.01,
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3)

for idx, (name, X, y_true, k) in enumerate(DATASETS):
    ax = fig.add_subplot(gs[idx // 3, idx % 3])

    smst = SMST(
        n_clusters=k,
        growth="student",
        growth_factor=4.0,
        alpha=0.01,
        k_neighbors=15,
        assign_remaining=False,
    )
    y_pred = smst.fit_predict(X)

    ari = adjusted_rand_score(y_true[y_true != -1], y_pred[y_true != -1]) \
          if (y_true != -1).any() else adjusted_rand_score(y_true, y_pred)

    # Plot clusters
    for c in range(k):
        mask = y_pred == c
        ax.scatter(X[mask, 0], X[mask, 1],
                   c=COLORS[c % len(COLORS)],
                   s=12, alpha=0.75, linewidths=0)

    # Plot noise
    noise_mask = y_pred == -1
    n_noise = noise_mask.sum()
    if n_noise:
        ax.scatter(X[noise_mask, 0], X[noise_mask, 1],
                   c="lightgray", s=14, marker="x",
                   linewidths=0.8, label=f"noise ({n_noise})")
        ax.legend(fontsize=7, loc="upper right")

    coverage = 100 * (1 - n_noise / len(y_pred))
    ax.set_title(
        f"{name}\n"
        f"ARI={ari:.3f}  noise={n_noise}  cov={coverage:.1f}%",
        fontsize=9,
    )
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "smst_demo.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Figure saved to {out}")
plt.show()
