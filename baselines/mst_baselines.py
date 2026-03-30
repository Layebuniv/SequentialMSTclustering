"""
Baseline MST-based Clustering Algorithms
=========================================

1. LDPMST — "Clustering with Local Density Peaks-Based Minimum Spanning Tree"
   Cheng et al., IEEE Transactions on Knowledge and Data Engineering, 2021
   DOI: 10.1109/TKDE.2019.2909055

2. MSTDC — "A Novel Minimum Spanning Tree Clustering Algorithm Based on Density Core"
   Gao et al., Computational Intelligence and Neuroscience, 2022
   DOI: 10.1155/2022/8496265

Included here for direct reproducibility of the benchmark comparisons
reported in:
    Layeb (2025). Sequential MST Forest Clustering with Student-t Adaptive
    Stopping and Round-Robin Fair Growth. Submitted to Information Sciences.

License: MIT
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from collections import defaultdict

__all__ = ["LDPMST", "MSTDC"]


# =============================================================================
# LDPMST
# =============================================================================

class LDPMST:
    """
    LDP-MST: Local Density Peaks based Minimum Spanning Tree clustering.

    Reference
    ---------
    Cheng D., Zhu Q., Huang J., Wu Q., Yang L.
    "Clustering with local density peaks-based minimum spanning tree."
    IEEE TKDE, 33(2), 374-387, 2021.  DOI: 10.1109/TKDE.2019.2909055

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    k : int
        Neighbourhood size for density and SNN distance computation.
        Typical values: 5–15.  Default: 5.
    """

    def __init__(self, n_clusters: int, k: int = 5):
        self.n_clusters = n_clusters
        self.k = k
        self.labels_ = None

    def _compute_density(self, D: np.ndarray) -> np.ndarray:
        n = len(D)
        k = min(self.k, n - 1)
        knn_dists = np.sort(D, axis=1)[:, 1:k + 1]
        d_c = knn_dists.mean()
        return np.sum(np.exp(-(knn_dists / d_c) ** 2), axis=1)

    def _find_peaks(self, D: np.ndarray, density: np.ndarray) -> np.ndarray:
        n = len(D)
        k = min(self.k, n - 1)
        is_peak = np.ones(n, dtype=bool)
        for i in range(n):
            knn_idx = np.argpartition(D[i], k + 1)[:k + 1]
            knn_idx = knn_idx[knn_idx != i][:k]
            if not np.all(density[i] > density[knn_idx]):
                is_peak[i] = False
        return np.where(is_peak)[0]

    def _snn_distance(self, D: np.ndarray, peak_idx: np.ndarray) -> np.ndarray:
        n = len(D)
        k = min(self.k, n - 1)
        knn_sets = []
        for i in range(n):
            idx = np.argpartition(D[i], k + 1)[:k + 1]
            idx = set(idx[idx != i][:k].tolist())
            knn_sets.append(idx)
        m = len(peak_idx)
        snn_D = np.zeros((m, m))
        for a in range(m):
            for b in range(a + 1, m):
                i, j = peak_idx[a], peak_idx[b]
                shared = len(knn_sets[i] & knn_sets[j])
                v = D[i, j] / (shared + 1) if shared > 0 else D[i, j]
                snn_D[a, b] = snn_D[b, a] = v
        return snn_D

    @staticmethod
    def _mst_cluster(weight_matrix: np.ndarray, n_cuts: int) -> np.ndarray:
        mst = minimum_spanning_tree(weight_matrix).toarray()
        edges = []
        rows, cols = np.nonzero(mst)
        for r, c in zip(rows, cols):
            if r < c:
                edges.append((mst[r, c], r, c))
        edges.sort(reverse=True)
        adj = defaultdict(list)
        for w, r, c in edges[n_cuts:]:
            adj[r].append(c)
            adj[c].append(r)
        n = weight_matrix.shape[0]
        labels = -np.ones(n, dtype=int)
        label = 0
        for start in range(n):
            if labels[start] == -1:
                queue = [start]
                labels[start] = label
                while queue:
                    node = queue.pop(0)
                    for nb in adj[node]:
                        if labels[nb] == -1:
                            labels[nb] = label
                            queue.append(nb)
                label += 1
        return labels

    def fit(self, X: np.ndarray) -> "LDPMST":
        n = len(X)
        D = cdist(X, X)
        density = self._compute_density(D)
        peak_idx = self._find_peaks(D, density)
        if len(peak_idx) < self.n_clusters:
            peak_idx = np.argsort(density)[-self.n_clusters:]
        snn_D = self._snn_distance(D, peak_idx)
        peak_labels = self._mst_cluster(snn_D, n_cuts=self.n_clusters - 1)
        labels = np.empty(n, dtype=int)
        peak_set = set(peak_idx.tolist())
        peak_positions = {p: i for i, p in enumerate(peak_idx)}
        for i in range(n):
            if i in peak_set:
                labels[i] = peak_labels[peak_positions[i]]
            else:
                labels[i] = peak_labels[np.argmin(D[i, peak_idx])]
        self.labels_   = labels
        self.peak_idx_ = peak_idx
        self.density_  = density
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# =============================================================================
# MSTDC
# =============================================================================

class MSTDC:
    """
    MST-DC: Density-Core based Minimum Spanning Tree Clustering.

    Reference
    ---------
    Gao Q., et al.
    "A Novel Minimum Spanning Tree Clustering Algorithm Based on Density Core."
    Computational Intelligence and Neuroscience, 2022, Article 8496265.
    DOI: 10.1155/2022/8496265

    Parameters
    ----------
    omega : float
        Edge-cutting multiplier: cut_θ = mean(edges) + omega × std(edges).
        The paper validates omega = 3 across all datasets.  Default: 3.0.
    """

    def __init__(self, omega: float = 3.0):
        self.omega = omega
        self.labels_ = None

    @staticmethod
    def _natural_neighbor_search(D: np.ndarray):
        n = D.shape[0]
        prev_zero = n
        rnn_count = np.zeros(n, dtype=int)
        for k in range(1, n):
            rnn_count[:] = 0
            for i in range(n):
                dists = D[i].copy()
                dists[i] = np.inf
                knn_idx = np.argpartition(dists, min(k, n - 2))[:k]
                for j in knn_idx:
                    rnn_count[j] += 1
            zero_count = int(np.sum(rnn_count == 0))
            if zero_count == 0 or zero_count == prev_zero:
                return k, rnn_count
            prev_zero = zero_count
        return n - 1, rnn_count

    @staticmethod
    def _extract_cores(rnn_count: np.ndarray, lambda_: int) -> np.ndarray:
        return np.where(rnn_count >= lambda_)[0]

    def _cluster_cores(self, core_D: np.ndarray) -> np.ndarray:
        mst = minimum_spanning_tree(core_D).toarray()
        rows, cols = np.nonzero(mst)
        edge_weights, edge_list = [], []
        for r, c in zip(rows, cols):
            w = mst[r, c] if mst[r, c] > 0 else mst[c, r]
            if r < c and w > 0:
                edge_weights.append(w)
                edge_list.append((w, r, c))
        if not edge_weights:
            return np.zeros(core_D.shape[0], dtype=int)
        ew = np.array(edge_weights)
        cut = ew.mean() + self.omega * ew.std()
        adj = defaultdict(list)
        for w, r, c in edge_list:
            if w <= cut:
                adj[r].append(c)
                adj[c].append(r)
        m = core_D.shape[0]
        labels = -np.ones(m, dtype=int)
        label = 0
        for start in range(m):
            if labels[start] == -1:
                queue = [start]
                labels[start] = label
                while queue:
                    node = queue.pop(0)
                    for nb in adj[node]:
                        if labels[nb] == -1:
                            labels[nb] = label
                            queue.append(nb)
                label += 1
        return labels

    @staticmethod
    def _rocf_filter(core_labels, cores, D, omega):
        unique, counts = np.unique(core_labels, return_counts=True)
        if len(unique) <= 1:
            return core_labels
        thresh = counts.mean() - omega * counts.std()
        small = unique[counts < max(thresh, 2)]
        if len(small) == 0:
            return core_labels
        cleaned = core_labels.copy()
        outlier_mask = np.isin(core_labels, small)
        surviving = cores[~outlier_mask]
        if len(surviving) == 0:
            return core_labels
        for idx in np.where(outlier_mask)[0]:
            orig = cores[idx]
            nearest = surviving[np.argmin(D[orig, surviving])]
            nearest_local = np.where(cores == nearest)[0][0]
            cleaned[idx] = core_labels[nearest_local]
        mapping, counter, result = {}, 0, np.empty_like(cleaned)
        for v in cleaned:
            if v not in mapping:
                mapping[v] = counter
                counter += 1
        for i, v in enumerate(cleaned):
            result[i] = mapping[v]
        return result

    def fit(self, X: np.ndarray) -> "MSTDC":
        n = len(X)
        D = cdist(X, X)
        lambda_, rnn_count = self._natural_neighbor_search(D)
        cores = self._extract_cores(rnn_count, lambda_)
        if len(cores) == 0:
            self.labels_ = np.arange(n)
            return self
        core_D = D[np.ix_(cores, cores)]
        core_labels = self._cluster_cores(core_D)
        core_labels = self._rocf_filter(core_labels, cores, D, self.omega)
        labels = np.empty(n, dtype=int)
        core_set = set(cores.tolist())
        for i in range(n):
            if i in core_set:
                local = np.where(cores == i)[0][0]
                labels[i] = core_labels[local]
            else:
                labels[i] = core_labels[np.argmin(D[i, cores])]
        self.labels_    = labels
        self.lambda_    = lambda_
        self.rnn_count_ = rnn_count
        self.cores_     = cores
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_
