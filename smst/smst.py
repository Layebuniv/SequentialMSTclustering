"""
SequentialMST (SMST) — Sequential MST Forest Clustering
with Student-t Adaptive Stopping and Round-Robin Fair Growth

Reference
---------
Layeb, A. (2025). Sequential MST Forest Clustering with Student-t Adaptive
Stopping and Round-Robin Fair Growth. Submitted to Information Sciences.

GitHub : https://github.com/Layebuniv/SequentialMSTclustering
Author : Abdesslem Layeb, University of Constantine 2, Algeria
Email  : Abdesslem.layeb@univ-constantine2.dz
License: MIT
"""

import warnings
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import t as student_t
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

__all__ = ["SMST"]


# ═══════════════════════════════════════════════════════════════════════════════
# Section 1 — k-NN density utility
# ═══════════════════════════════════════════════════════════════════════════════

def _knn_density(X: np.ndarray, k: int):
    """
    Compute local density estimates via k-nearest neighbours.

    Parameters
    ----------
    X : ndarray, shape (n, d)
    k : int — neighbourhood size

    Returns
    -------
    rho   : ndarray (n,) — density = 1 / (mean_kNN_dist + eps)
    d_avg : ndarray (n,) — mean kNN distance (crowding proxy)
    """
    k = min(k, len(X) - 1)
    if k < 1:
        return np.ones(len(X)), np.ones(len(X))

    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dists, _ = nbrs.kneighbors(X)
    d_avg = dists[:, 1:].mean(axis=1) + 1e-9   # exclude self
    return 1.0 / d_avg, d_avg


# ═══════════════════════════════════════════════════════════════════════════════
# Section 2 — Seed selection strategies
# ═══════════════════════════════════════════════════════════════════════════════

class _SeedSelector:
    """
    Encapsulates all seed-selection strategies.

    Strategies
    ----------
    dense_farthest   : (default) greedy density × spread — §3.5 of the paper
    density_peaks    : Rodriguez & Laio (2014) ρ·δ score
    kmeans_plusplus  : k-means++ (Arthur & Vassilvitskii, 2007)
    crowding_farthest: NSGA-II-inspired objective-space crowding
    random           : uniform random baseline
    """

    STRATEGIES = {
        "dense_farthest", "density_peaks",
        "kmeans_plusplus", "crowding_farthest", "random",
    }

    def __init__(self, strategy: str, n_clusters: int,
                 k_neighbors: int = 15, eta: float = 1.5,
                 random_state: int = 42):
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"seed_strategy must be one of {self.STRATEGIES}, "
                f"got '{strategy}'"
            )
        self.strategy     = strategy
        self.n_clusters   = n_clusters
        self.k_neighbors  = k_neighbors
        self.eta          = eta          # spread exponent in dense_farthest
        self.random_state = random_state

    def select(self, X: np.ndarray) -> list:
        """Return an ordered list of `n_clusters` seed indices."""
        rho, _ = _knn_density(X, self.k_neighbors)

        if self.strategy == "dense_farthest":
            return self._dense_farthest(X, rho)
        elif self.strategy == "density_peaks":
            return self._density_peaks(X, rho)
        elif self.strategy == "kmeans_plusplus":
            return self._kmeans_plusplus(X, rho)
        elif self.strategy == "crowding_farthest":
            return self._crowding_farthest(X, rho)
        else:
            return self._random(X)

    # ── Dense-Farthest (Algorithm 3 of the paper) ─────────────────────────
    def _dense_farthest(self, X: np.ndarray, rho: np.ndarray) -> list:
        """
        Greedy seed selection maximising score(x) = ρ(x) · (min_{s∈S} d(x,s))^η.
        First seed is the globally densest point.
        """
        seeds = [int(np.argmax(rho))]
        while len(seeds) < self.n_clusters:
            dists = np.min(
                [np.linalg.norm(X - X[s], axis=1) for s in seeds], axis=0
            )
            score = rho * (dists ** self.eta)
            score[seeds] = -np.inf
            seeds.append(int(np.argmax(score)))
        return seeds

    # ── Density Peaks ────────────────────────────────────────────────────
    def _density_peaks(self, X: np.ndarray, rho: np.ndarray) -> list:
        n = len(X)
        delta = np.zeros(n)
        for i in range(n):
            higher = np.where(rho > rho[i])[0]
            delta[i] = (
                np.min(np.linalg.norm(X[i] - X[higher], axis=1))
                if len(higher) else
                np.max(np.linalg.norm(X[i] - X, axis=1))
            )
        return np.argsort(-(rho * delta))[:self.n_clusters].tolist()

    # ── k-means++ ────────────────────────────────────────────────────────
    def _kmeans_plusplus(self, X: np.ndarray, rho: np.ndarray) -> list:
        rng = np.random.RandomState(self.random_state)
        seeds = [int(np.argmax(rho))]
        while len(seeds) < self.n_clusters:
            dists_sq = np.min(
                [np.linalg.norm(X - X[s], axis=1) ** 2 for s in seeds], axis=0
            )
            probs = dists_sq / (dists_sq.sum() + 1e-12)
            seeds.append(int(rng.choice(len(X), p=probs)))
        return seeds

    # ── Crowding-Farthest (NSGA-II inspired) ─────────────────────────────
    def _crowding_farthest(self, X: np.ndarray, rho: np.ndarray) -> list:
        n = len(X)
        seeds = []
        min_d = np.full(n, np.inf)
        rho_n = (rho - rho.min()) / (rho.max() - rho.min() + 1e-9)

        for it in range(self.n_clusters):
            if it == 0:
                scores = rho_n
            else:
                d_n = (min_d - min_d.min()) / (min_d.max() - min_d.min() + 1e-9)
                obj = np.column_stack([rho_n, d_n])
                scores = self._crowding_scores(obj, seeds)

            mask = np.ones(n, dtype=bool)
            mask[seeds] = False
            best = int(np.argmax(np.where(mask, scores, -np.inf)))
            seeds.append(best)
            min_d = np.minimum(min_d, np.linalg.norm(X - X[best], axis=1))

        return seeds

    @staticmethod
    def _crowding_scores(obj: np.ndarray, seeds: list) -> np.ndarray:
        n, ndim = obj.shape
        crowding = np.zeros(n)
        for dim in range(ndim):
            idx = np.argsort(obj[:, dim])
            vals = obj[idx, dim]
            crowding[idx[0]] = crowding[idx[-1]] = np.inf
            rng = vals[-1] - vals[0] + 1e-9
            for i in range(1, n - 1):
                crowding[idx[i]] += (vals[i + 1] - vals[i - 1]) / rng
        crowding[seeds] = -np.inf
        return crowding

    # ── Random ────────────────────────────────────────────────────────────
    def _random(self, X: np.ndarray) -> list:
        rng = np.random.RandomState(self.random_state)
        return rng.choice(len(X), self.n_clusters, replace=False).tolist()


# ═══════════════════════════════════════════════════════════════════════════════
# Section 3 — Main SMST algorithm
# ═══════════════════════════════════════════════════════════════════════════════

class SMST(BaseEstimator, ClusterMixin):
    """
    SequentialMST (SMST) Clustering.

    K local minimum spanning trees grow simultaneously from density-informed
    seeds in a Round-Robin schedule (Algorithm 1).  Contested points are
    awarded to the nearest cluster.  Each cluster halts autonomously when
    its expansion distance exceeds its per-cluster Student-t predictive
    interval (Algorithm 2).  Unabsorbed points are labelled –1 (noise).

    Parameters
    ----------
    n_clusters : int
        Number of clusters K.
    seed_strategy : str
        One of {'dense_farthest', 'density_peaks', 'kmeans_plusplus',
        'crowding_farthest', 'random'}.  Default: 'dense_farthest'.
    growth : str
        Stopping criterion variant.  One of:
        'student'  — one-sided Student-t predictive interval (paper default),
        'meanstd'  — μ + γ·σ,
        'quantile' — empirical quantile × γ,
        'iqr'      — Q3 + γ·IQR,
        'median'   — median + γ·MAD.
    growth_factor : float
        Multiplier γ applied to the interval width.  Default: 4.0.
        Recommended range: [2.5, 4.0] (see §4.8).
    growth_quantile : float
        Quantile level used only when growth='quantile'.  Default: 0.9.
    alpha : float
        Significance level for the Student-t quantile.  Default: 0.01.
    min_pts : int
        Minimum number of absorbed edges before the threshold is active.
        Default: 2.
    k_neighbors : int
        Number of neighbours for density estimation in seed selection.
        Default: 15.
    eta : float
        Spread exponent in Dense-Farthest seed selection (§3.5).
        Default: 1.5.
    assign_remaining : bool
        If True, run the orphan-assignment post-pass to absorb borderline
        unassigned points.  Default: False (enables native noise detection).
    leniency : float
        Orphan acceptance radius = stopping_dist[c] × leniency.
        Active only when assign_remaining=True.  Default: 1.5.
    noise_percentile : float
        Density gate for orphan pass: points sparser than this percentile
        of d_avg are kept as noise.  Default: 90.
    random_state : int
        Random seed.  Default: 42.
    verbose : bool
        Print per-round diagnostics.  Default: False.

    Attributes
    ----------
    labels_ : ndarray, shape (n,)
        Cluster labels.  –1 denotes noise.
    roots_ : list of int
        Indices of seed points, one per cluster.
    base_dists_ : dict {int: list[float]}
        Absorbed expansion distances per cluster.
    stopping_dist_ : dict {int: float}
        Gap distance that stopped each cluster.

    Examples
    --------
    >>> from smst.smst import SMST
    >>> from sklearn.datasets import make_moons
    >>> X, _ = make_moons(n_samples=300, noise=0.05, random_state=0)
    >>> labels = SMST(n_clusters=2, growth_factor=4.0).fit_predict(X)
    """

    GROWTH_OPTIONS = ('student', 'meanstd', 'quantile', 'iqr', 'median')

    def __init__(
        self,
        n_clusters:       int   = 2,
        seed_strategy:    str   = "dense_farthest",
        growth:           str   = "student",
        growth_factor:    float = 4.0,
        growth_quantile:  float = 0.9,
        alpha:            float = 0.01,
        min_pts:          int   = 2,
        k_neighbors:      int   = 15,
        eta:              float = 1.5,
        assign_remaining: bool  = False,
        leniency:         float = 1.5,
        noise_percentile: float = 90.0,
        random_state:     int   = 42,
        verbose:          bool  = False,
    ):
        if growth not in self.GROWTH_OPTIONS:
            raise ValueError(
                f"`growth` must be one of {self.GROWTH_OPTIONS}, got '{growth}'"
            )
        self.n_clusters       = n_clusters
        self.seed_strategy    = seed_strategy
        self.growth           = growth
        self.growth_factor    = growth_factor
        self.growth_quantile  = growth_quantile
        self.alpha            = alpha
        self.min_pts          = min_pts
        self.k_neighbors      = k_neighbors
        self.eta              = eta
        self.assign_remaining = assign_remaining
        self.leniency         = leniency
        self.noise_percentile = noise_percentile
        self.random_state     = random_state
        self.verbose          = verbose

        self.labels_        = None
        self.roots_         = []
        self.base_dists_    = None
        self.stopping_dist_ = None

    # ── Algorithm 2: stopping threshold ───────────────────────────────────────

    def _threshold(self, history: list) -> float:
        """Compute the stopping threshold τ from the current edge history."""
        if len(history) < self.min_pts:
            return np.inf

        bd = np.array(history)
        gf = self.growth_factor

        if self.growth == 'student':
            m = len(bd)
            if m < 2:
                return np.inf
            sigma = bd.std(ddof=1)
            if sigma < 1e-12:          # degenerate: all distances identical
                return 1.5 * bd.mean()
            t_crit = student_t.ppf(1.0 - self.alpha, df=m - 1)
            return bd.mean() + gf * t_crit * sigma * np.sqrt(1.0 + 1.0 / m)

        if self.growth == 'meanstd':
            return bd.mean() + gf * bd.std()

        if self.growth == 'quantile':
            return np.quantile(bd, self.growth_quantile) * gf

        if self.growth == 'iqr':
            q1, q3 = np.quantile(bd, [0.25, 0.75])
            return q3 + gf * max(q3 - q1, 1e-6)

        if self.growth == 'median':
            med = np.median(bd)
            mad = max(np.median(np.abs(bd - med)), 1e-6)
            return med + gf * mad

        return np.inf

    # ── Algorithm 1: Round-Robin growth ───────────────────────────────────────

    def _grow_roundrobin(self, roots, unassigned, D, n):
        """
        Round-Robin competitive expansion (§3.2 – §3.4).

        Returns
        -------
        labels        : ndarray (n,)
        base_dists    : dict {cluster_id: list[float]}
        stopping_dist : dict {cluster_id: float}
        """
        K = self.n_clusters
        labels = np.full(n, -1, dtype=int)
        for c, r in enumerate(roots):
            labels[r] = c

        available = np.zeros(n, dtype=bool)
        for idx in unassigned:
            available[idx] = True

        # Frontier distances: D_k(x) = min_{y in C_k} d(y, x)
        frontier = {c: D[roots[c]].copy() for c in range(K)}
        base_dists    = {c: [] for c in range(K)}
        stopping_dist = {}
        stopped       = [False] * K

        while available.any():
            active = [c for c in range(K) if not stopped[c]]
            if not active:
                break

            # Pass 1: each active cluster nominates its nearest available point
            proposals = {}
            for c in active:
                masked = np.where(available, frontier[c], np.inf)
                x = int(np.argmin(masked))
                proposals[c] = (x, float(masked[x]))

            # Pass 2: resolve contests — nearest cluster wins
            point_to_winner = {}
            for c, (x, d) in proposals.items():
                if x not in point_to_winner or d < point_to_winner[x][0]:
                    point_to_winner[x] = (d, c)

            winning = {c for (_, c) in point_to_winner.values()}

            # Pass 3: absorb or stop
            progress = False
            for c in active:
                if c not in winning:
                    continue
                x, d = proposals[c]

                if d > self._threshold(base_dists[c]):
                    stopped[c] = True
                    stopping_dist[c] = d
                    if self.verbose:
                        print(f"  Cluster {c}: STOPPED  "
                              f"gap_dist={d:.4f}  "
                              f"threshold={self._threshold(base_dists[c]):.4f}  "
                              f"absorbed={len(base_dists[c])}")
                    continue

                # Absorb
                base_dists[c].append(d)
                labels[x] = c
                available[x] = False
                # Frontier relaxation: D_k(x) = min(D_k(x), d(x*, x))
                frontier[c] = np.minimum(frontier[c], D[x])
                progress = True

            if not progress:
                break

        # Clusters that exhausted all points — record max absorbed edge
        for c in range(K):
            if c not in stopping_dist:
                stopping_dist[c] = (
                    max(base_dists[c]) if base_dists[c]
                    else float(np.median(D))
                )

        return labels, base_dists, stopping_dist

    # ── Optional orphan-assignment post-pass ──────────────────────────────────

    def _assign_orphans(self, X, labels, D, base_dists, stopping_dist):
        """
        Two-stage orphan absorption (active when assign_remaining=True).

        Stage 1 — density gate: discard points sparser than the
                   noise_percentile of all d_avg values.
        Stage 2 — per-cluster acceptance radius:
                   accept if dist_to_cluster ≤ stopping_dist[c] × leniency.
        """
        orphans = np.where(labels == -1)[0]
        if len(orphans) == 0:
            return labels

        _, d_avg = _knn_density(X, self.k_neighbors)
        cutoff = np.percentile(d_avg, self.noise_percentile)
        dense_mask = d_avg[orphans] <= cutoff

        active_c = [c for c in range(self.n_clusters) if np.any(labels == c)]

        for i, oidx in enumerate(orphans):
            if not dense_mask[i]:
                continue   # remains noise

            # Find nearest active cluster
            nearest_c, nearest_d = None, np.inf
            for c in active_c:
                members = np.where(labels == c)[0]
                d = float(D[oidx, members].min())
                if d < nearest_d:
                    nearest_d, nearest_c = d, c

            if nearest_c is None:
                continue

            radius = stopping_dist[nearest_c] * self.leniency
            if nearest_d <= radius:
                labels[oidx] = nearest_c

        return labels

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, X, y=None):
        """
        Fit SMST to data X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        n = len(X)

        if n > 15_000:
            warnings.warn(
                f"n={n} may cause high memory usage with the dense O(n²) "
                "distance matrix.  Consider the sparse k-NN variant for "
                "n > 15 000."
            )

        D = cdist(X, X)

        # 1. Seed selection (Algorithm 3)
        selector = _SeedSelector(
            strategy=self.seed_strategy,
            n_clusters=self.n_clusters,
            k_neighbors=self.k_neighbors,
            eta=self.eta,
            random_state=self.random_state,
        )
        seed_indices = selector.select(X)

        unassigned = set(range(n))
        self.roots_ = []
        available_seeds = list(seed_indices)

        for c in range(self.n_clusters):
            root = next((s for s in available_seeds if s in unassigned), None)
            if root is None:
                root = next(iter(unassigned))
            self.roots_.append(root)
            unassigned.discard(root)
            if root in available_seeds:
                available_seeds.remove(root)

            if self.verbose:
                print(f"Cluster {c}: seed={root}  "
                      f"[strategy='{self.seed_strategy}']")

        # 2. Round-Robin growth (Algorithms 1 & 2)
        labels, base_dists, stopping_dist = self._grow_roundrobin(
            self.roots_, unassigned, D, n
        )
        self.base_dists_    = base_dists
        self.stopping_dist_ = stopping_dist

        # 3. Optional orphan pass
        if self.assign_remaining:
            labels = self._assign_orphans(
                X, labels, D, base_dists, stopping_dist
            )

        self.labels_ = labels
        return self

    def fit_predict(self, X, y=None):
        """Fit and return cluster labels."""
        return self.fit(X).labels_
