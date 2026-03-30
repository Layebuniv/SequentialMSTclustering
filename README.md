# SequentialMST (SMST)

**Sequential MST Forest Clustering with Student-*t* Adaptive Stopping and Round-Robin Fair Growth**

> Layeb, A. (2025). *Sequential MST Forest Clustering with Student-t Adaptive Stopping and Round-Robin Fair Growth*. Submitted to **Information Sciences** (Elsevier, Q1).

---

## Overview

SequentialMST (SMST) is a graph-based clustering algorithm that replaces the classical *build-then-cut* MST paradigm with a **simultaneous competitive growth** process.

Classical MST clustering constructs a single global spanning tree and infers cluster boundaries post-hoc.  This two-stage design prevents any cluster from controlling its own boundary during tree construction, causing systematic errors on variable-density and multi-scale datasets.

SMST instead grows *K* local minimum spanning trees **simultaneously** from density-informed seeds in a **Round-Robin schedule**:

- At every round, each active cluster proposes its nearest unassigned point.
- Contested points are awarded to the **geometrically closest** proposing cluster.
- Each cluster halts **autonomously** when its next expansion distance exceeds a **per-cluster Student-*t* predictive interval** calibrated to its own growth history.
- Unabsorbed points are natively labelled **−1 (noise)** — no post-hoc filter required.

---

## Key Results (Gagolewski v1.1 Benchmark, 89 test cases)

| Algorithm | Mean ARI | Mean AMI | Mean V | Rank |
|-----------|----------|----------|--------|------|
| **SMST (ours)** | **0.686** | **0.745** | **0.747** | **1** |
| HDBSCAN   | 0.632 | 0.705 | 0.707 | 2 |
| Spectral  | 0.616 | 0.709 | 0.712 | 3 |
| MSTDC     | 0.599 | 0.683 | 0.686 | 4 |
| GMM       | 0.592 | 0.647 | 0.650 | 5 |
| LDPMST    | 0.553 | 0.615 | 0.618 | 6 |
| K-Means   | 0.509 | 0.581 | 0.584 | 7 |
| Ward      | 0.508 | 0.590 | 0.593 | 8 |
| MST (cut) | 0.430 | 0.482 | 0.488 | 9 |

- **FCPS battery** (non-convex shapes): ARI = **0.973** — highest across all algorithms.
- Significantly outperforms LDPMST, K-Means, Ward, MST on all metrics (Wilcoxon, *p* < 0.001).
- Statistically indistinguishable from HDBSCAN, Spectral, MSTDC, GMM.
- Empirical runtime: **O(n^1.10)** — sub-quadratic due to early per-cluster halting.
- Noise detection: mean **precision 0.811**, recall 0.205 across 16 ground-truth noise datasets.

---

## Repository Structure

```
SequentialMSTclustering/
│
├── smst/
│   ├── __init__.py
│   └── smst.py                  ← Main SMST algorithm (Algorithms 1–3)
│
├── baselines/
│   ├── __init__.py
│   └── mst_baselines.py         ← LDPMST and MSTDC implementations
│
├── benchmark/
│   ├── run_benchmark.py         ← Gagolewski benchmark runner
│   └── evaluate.py              ← Metrics aggregation (ARI / AMI / V / noise)
│
├── examples/
│   └── demo.py                  ← Quick-start demo on synthetic datasets
│
├── results/                     ← Created by run_benchmark.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/Layebuniv/SequentialMSTclustering.git
cd SequentialMSTclustering
pip install -r requirements.txt
```

---

## Quick Start

```python
from smst.smst import SMST
from sklearn.datasets import make_moons

X, y_true = make_moons(n_samples=300, noise=0.05, random_state=0)

smst = SMST(
    n_clusters=2,
    growth="student",      # Student-t predictive interval (default)
    growth_factor=4.0,     # γ — recommended range [2.5, 4.0]
    alpha=0.01,            # significance level
    k_neighbors=15,        # for Dense-Farthest seed selection
    assign_remaining=False # False → native noise detection
)

labels = smst.fit_predict(X)
# labels: array of integers, -1 = noise
```

Run the demo:
```bash
python examples/demo.py
```

---

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_clusters` | 2 | Number of clusters *K* |
| `seed_strategy` | `'dense_farthest'` | Seed selection: `dense_farthest`, `density_peaks`, `kmeans_plusplus`, `crowding_farthest`, `random` |
| `growth` | `'student'` | Stopping rule: `student`, `meanstd`, `quantile`, `iqr`, `median` |
| `growth_factor` | `4.0` | Multiplier γ on the predictive interval width |
| `alpha` | `0.01` | Significance level for Student-*t* quantile |
| `min_pts` | `2` | Minimum absorbed edges before threshold is active |
| `k_neighbors` | `15` | Neighbourhood size for density estimation |
| `eta` | `1.5` | Spread exponent in Dense-Farthest (§3.5 of paper) |
| `assign_remaining` | `False` | If `True`, run orphan-absorption post-pass |
| `leniency` | `1.5` | Orphan radius = `stopping_dist × leniency` |
| `random_state` | `42` | Random seed |
| `verbose` | `False` | Print per-round diagnostics |

**Recommended defaults** (as used in all paper experiments):  
`growth='student'`, `growth_factor=4.0`, `alpha=0.01`, `k_neighbors=15`, `eta=1.5`, `assign_remaining=False`.

---

## Reproducing the Paper Results

### 1. Download the benchmark data

```bash
git clone https://github.com/gagolews/clustering-data-v1.git
pip install clustering-benchmarks
```

### 2. Run all algorithms on all 89 test cases

```bash
python benchmark/run_benchmark.py
```

Results are written to `results/<battery>/<dataset>_k<k>_results.csv` and `_scores.csv`.

### 3. Aggregate and compute all metrics

```bash
python benchmark/evaluate.py --results results/
```

This produces:
- `results/summary_ARI.csv`, `summary_AMI.csv`, `summary_V.csv`
- `results/summary_noise_detection.csv`
- `results/overall_ranking.csv`

---

## Theoretical Guarantees

| Result | Statement |
|--------|-----------|
| Proposition 1 | Monotone frontier contraction: D_k^(t+1)(x) ≤ D_k^(t)(x) |
| Theorem 3 | Finite termination in at most *n* − *K* rounds |
| Proposition 4 | Scale invariance under uniform distance rescaling |
| Theorem 6 | Assignment stability under bounded input noise (margin condition Δ > 4ε) |
| Proposition 7 | Stopping threshold shifts by O(ε) under bounded perturbation |

---

## Baseline Algorithms

The `baselines/` module includes faithful Python implementations of:

- **LDPMST** — Cheng et al., *IEEE TKDE* 33(2), 374–387, 2021.  
  DOI: [10.1109/TKDE.2019.2909055](https://doi.org/10.1109/TKDE.2019.2909055)

- **MSTDC** — Gao et al., *Computational Intelligence and Neuroscience*, 2022.  
  DOI: [10.1155/2022/8496265](https://doi.org/10.1155/2022/8496265)

Both are included for direct reproducibility and are used as baselines in the paper comparison.

---

## Citation

If you use SMST or the baseline implementations in your research, please cite:

```bibtex
@article{layeb2025smst,
  author  = {Layeb, Abdesslem},
  title   = {Sequential {MST} Forest Clustering with {Student-$t$} Adaptive
             Stopping and {Round-Robin} Fair Growth},
  journal = {Information Sciences},
  year    = {2025},
  note    = {Under review}
}
```

---

## Author

**Abdesslem Layeb**  
Laboratory LISIA, Computer Science Department  
University of Constantine 2 — Abdelhamid Mehri, Algeria  
📧 Abdesslem.layeb@univ-constantine2.dz

---

## License

MIT — see [LICENSE](LICENSE).
