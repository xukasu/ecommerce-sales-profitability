"""Fit and reuse customer segments from reference-period purchase features."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


_SCALED_COLUMNS = (0, 2)
_FIT_SEED = 42
_COMPARISON_SEED = 73
_N_INIT = 10
_MIN_CLUSTER_SHARE = 0.05
_SILHOUETTE_SAMPLE_SIZE = 1200


@dataclass(frozen=True)
class CandidateDiagnostics:
    k: int
    silhouette: float
    seed_ari: float
    min_cluster_share: float
    meets_minimum_size: bool
    selected: bool


@dataclass(frozen=True)
class SegmentationModel:
    candidates: tuple[CandidateDiagnostics, ...]
    _scaler: StandardScaler
    _estimator: KMeans
    _canonical_labels: np.ndarray

    @property
    def selected_k(self) -> int:
        return self._estimator.n_clusters

    def assign(self, features: np.ndarray) -> np.ndarray:
        """Assign reference segment IDs to rows in the same feature order."""
        logged = _log_features(features)
        if not len(logged):
            return np.empty(0, dtype=int)
        logged[:, _SCALED_COLUMNS] = self._scaler.transform(logged[:, _SCALED_COLUMNS])
        with threadpool_limits(limits=1):
            return self._canonical_labels[self._estimator.predict(logged)]


def _log_features(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("expected three feature columns: recency, purchase count, merchandise")
    if np.iscomplexobj(values):
        raise ValueError("customer features must contain real numbers")
    try:
        values = values.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("customer features must contain real numbers") from exc
    if not np.isfinite(values).all():
        raise ValueError("customer features must be finite")
    if (values[:, _SCALED_COLUMNS] < 0).any():
        raise ValueError("recency and merchandise must be nonnegative")
    purchase_counts = values[:, 1]
    if (purchase_counts < 1).any() or (purchase_counts != np.floor(purchase_counts)).any():
        raise ValueError("purchase counts must be positive integers")
    return np.log1p(values)


def _silhouette_indices(estimators: Iterable[KMeans], n_samples: int) -> np.ndarray:
    if n_samples <= _SILHOUETTE_SAMPLE_SIZE:
        return np.arange(n_samples)

    order = np.random.default_rng(_FIT_SEED).permutation(n_samples)
    included = np.zeros(n_samples, dtype=bool)
    # Use one sample for all candidates and keep a representative of each cluster.
    for estimator in estimators:
        _, first_positions = np.unique(estimator.labels_[order], return_index=True)
        included[first_positions] = True
    remaining = _SILHOUETTE_SAMPLE_SIZE - np.count_nonzero(included)
    included[np.flatnonzero(~included)[:remaining]] = True
    return order[included]


def fit_segmentation(features: np.ndarray) -> SegmentationModel:
    """Fit candidates using recency in days, purchase count and merchandise in BRL."""
    logged = _log_features(features)
    if len(logged) < 3:
        raise ValueError("customer segmentation requires at least three reference rows")

    # Keep log purchase count in its original scale so rare repeat orders cannot
    # dominate distances through variance scaling.
    scaler = StandardScaler()
    logged[:, _SCALED_COLUMNS] = scaler.fit_transform(logged[:, _SCALED_COLUMNS])
    max_k = min(5, len(logged) - 1, len(np.unique(logged, axis=0)))
    if max_k < 2:
        raise ValueError("customer segmentation requires distinct reference feature rows")

    fitted: dict[int, tuple[KMeans, float, float]] = {}
    diagnostics = []
    with threadpool_limits(limits=1):
        for k in range(2, max_k + 1):
            estimator = KMeans(n_clusters=k, random_state=_FIT_SEED, n_init=_N_INIT).fit(logged)
            counts = np.bincount(estimator.labels_, minlength=k)
            if not counts.all():
                continue
            comparison = KMeans(n_clusters=k, random_state=_COMPARISON_SEED, n_init=_N_INIT)
            comparison_labels = comparison.fit_predict(logged)
            seed_ari = float(adjusted_rand_score(estimator.labels_, comparison_labels))
            fitted[k] = estimator, seed_ari, float(counts.min() / len(logged))

        indices = _silhouette_indices((fit[0] for fit in fitted.values()), len(logged))
        sample = logged[indices]
        for k, (estimator, seed_ari, min_cluster_share) in fitted.items():
            silhouette = float(silhouette_score(sample, estimator.labels_[indices]))
            if np.isfinite(silhouette):
                diagnostics.append(
                    CandidateDiagnostics(
                        k=k,
                        silhouette=silhouette,
                        seed_ari=seed_ari,
                        min_cluster_share=min_cluster_share,
                        meets_minimum_size=min_cluster_share >= _MIN_CLUSTER_SHARE,
                        selected=False,
                    )
                )

    if not diagnostics:
        raise ValueError("customer segmentation could not fit a valid partition")
    eligible = [candidate for candidate in diagnostics if candidate.meets_minimum_size]
    selected = max(eligible or diagnostics, key=lambda candidate: (candidate.silhouette, -candidate.k))

    estimator = fitted[selected.k][0]
    centers = estimator.cluster_centers_
    center_order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
    canonical_labels = np.empty(selected.k, dtype=int)
    canonical_labels[center_order] = np.arange(1, selected.k + 1)
    return SegmentationModel(
        candidates=tuple(
            replace(candidate, selected=candidate.k == selected.k) for candidate in diagnostics
        ),
        _scaler=scaler,
        _estimator=estimator,
        _canonical_labels=canonical_labels,
    )
