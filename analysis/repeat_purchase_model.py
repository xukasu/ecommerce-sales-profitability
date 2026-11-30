"""Compare first-purchase repeat propensity with a training-prevalence baseline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

if TYPE_CHECKING:
    from repeat_purchase_data import Example


_BOOTSTRAP_SEED = 42
_BOOTSTRAP_SAMPLES = 300


@dataclass(frozen=True)
class ModelMetrics:
    model: str
    average_precision: float
    brier_score: float
    predicted_mean_probability: float
    top_decile_precision: float
    top_decile_recall: float
    top_decile_lift: float


@dataclass(frozen=True)
class Evaluation:
    baseline: ModelMetrics
    logistic: ModelMetrics
    average_precision_delta: float
    ap_delta_ci_low: float | None
    ap_delta_ci_high: float | None
    review_capacity: int
    bootstrap_samples: int


def _feature_columns(examples: Sequence[Example]) -> tuple[np.ndarray, np.ndarray]:
    months = np.asarray([example.index_date.month - 1 for example in examples], dtype=float)
    angles = 2 * np.pi * months / 12
    seasonal = np.column_stack((np.sin(angles), np.cos(angles)))
    categorical = np.asarray(
        [(example.index_date.weekday(), example.state) for example in examples],
        dtype=object,
    )
    return seasonal, categorical


def _predict_probabilities(
    train: Sequence[Example], test: Sequence[Example], train_labels: np.ndarray
) -> np.ndarray:
    train_seasonal, train_categories = _feature_columns(train)
    test_seasonal, test_categories = _feature_columns(test)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_features = np.column_stack((train_seasonal, encoder.fit_transform(train_categories)))
    test_features = np.column_stack((test_seasonal, encoder.transform(test_categories)))
    with threadpool_limits(limits=1):
        classifier = LogisticRegression(max_iter=1000).fit(train_features, train_labels)
        return classifier.predict_proba(test_features)[:, 1]


def _score(
    model: str, labels: np.ndarray, probabilities: np.ndarray, capacity: int
) -> ModelMetrics:
    cutoff_index = len(labels) - capacity
    cutoff = np.partition(probabilities, cutoff_index)[cutoff_index]
    above_cutoff = probabilities > cutoff
    tied_at_cutoff = probabilities == cutoff
    remaining_slots = capacity - np.count_nonzero(above_cutoff)
    # Allocate the remaining slots in expectation under uniform tie-breaking.
    expected_positives = labels[above_cutoff].sum() + remaining_slots * labels[tied_at_cutoff].mean()
    precision = float(expected_positives / capacity)
    return ModelMetrics(
        model=model,
        average_precision=float(average_precision_score(labels, probabilities)),
        brier_score=float(brier_score_loss(labels, probabilities)),
        predicted_mean_probability=float(probabilities.mean()),
        top_decile_precision=precision,
        top_decile_recall=float(expected_positives / labels.sum()),
        top_decile_lift=precision / float(labels.mean()),
    )


def _bootstrap_ap_delta(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[float | None, float | None, int]:
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    # A fixed order makes the resamples independent of the held-out input order.
    order = np.lexsort((labels, probabilities))
    labels, probabilities = labels[order], probabilities[order]
    deltas = []
    for _ in range(_BOOTSTRAP_SAMPLES):
        indices = rng.integers(len(labels), size=len(labels))
        sampled_labels = labels[indices]
        prevalence = sampled_labels.mean()
        if 0 < prevalence < 1:
            # The average precision of a constant score is the sample's prevalence.
            delta = average_precision_score(sampled_labels, probabilities[indices]) - prevalence
            deltas.append(delta)
    if len(deltas) < 2:
        return None, None, len(deltas)
    low, high = np.quantile(deltas, (0.025, 0.975))
    return float(low), float(high), len(deltas)


def evaluate_models(train: Sequence[Example], test: Sequence[Example]) -> Evaluation:
    """Fit on the training cohort and score both models on the held-out cohort."""
    train_labels = np.asarray([example.repeated for example in train], dtype=bool)
    test_labels = np.asarray([example.repeated for example in test], dtype=bool)
    for cohort, labels in (("Training", train_labels), ("Held-out", test_labels)):
        if not labels.any() or labels.all():
            raise ValueError(f"{cohort} cohort must contain both repeat and non-repeat outcomes.")

    capacity = (len(test_labels) + 9) // 10
    baseline_probabilities = np.full(len(test_labels), train_labels.mean())
    logistic_probabilities = _predict_probabilities(train, test, train_labels)
    baseline = _score("baseline", test_labels, baseline_probabilities, capacity)
    logistic = _score("logistic", test_labels, logistic_probabilities, capacity)
    low, high, bootstrap_samples = _bootstrap_ap_delta(test_labels, logistic_probabilities)
    return Evaluation(
        baseline=baseline,
        logistic=logistic,
        average_precision_delta=logistic.average_precision - baseline.average_precision,
        ap_delta_ci_low=low,
        ap_delta_ci_high=high,
        review_capacity=capacity,
        bootstrap_samples=bootstrap_samples,
    )
