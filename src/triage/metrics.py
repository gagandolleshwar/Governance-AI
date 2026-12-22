"""Metrics for one question: if a person can only read some answers, how many bad ones do they find?"""

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def _checked(bad, score) -> Tuple[np.ndarray, np.ndarray]:
    bad, score = np.asarray(bad).astype(bool), np.asarray(score, dtype=float)
    if len(bad) != len(score):
        raise ValueError("bad and score need the same length")
    if np.isnan(score).any():
        raise ValueError("score has missing values")
    if not bad.any() or bad.all():
        raise ValueError("need at least one bad and one good answer")
    return bad, score


def bad_found_at(bad, score, share: float) -> float:
    """Number of bad answers in the *share* of answers with the highest score.

    Answers with the same score at the cut are counted by their average, so the
    result never depends on row order. With one score for everything this gives
    the same number as reading at random.
    """
    bad, score = _checked(bad, score)
    budget = share * len(bad)
    values, group = np.unique(-score, return_inverse=True)
    size = np.bincount(group, minlength=len(values)).astype(float)
    hits = np.bincount(group, weights=bad, minlength=len(values))
    before = np.concatenate([[0.0], np.cumsum(size)[:-1]])
    read = np.clip(budget - before, 0, size)
    return float((hits * read / size).sum())


def recall_at(bad, score, share: float = 0.2) -> float:
    """Share of all bad answers that a person finds by reading the top *share*."""
    return bad_found_at(bad, score, share) / float(np.asarray(bad).astype(bool).sum())


def precision_at(bad, score, share: float = 0.2) -> float:
    """Share of the answers they read that turn out to be bad."""
    return bad_found_at(bad, score, share) / (share * len(np.asarray(bad)))


def summary(bad, score) -> Dict[str, float]:
    bad, score = _checked(bad, score)
    return {
        "found_reading_10pct": recall_at(bad, score, 0.1),
        "found_reading_20pct": recall_at(bad, score, 0.2),
        "found_reading_30pct": recall_at(bad, score, 0.3),
        "right_flags_20pct": precision_at(bad, score, 0.2),
        "auc": float(roc_auc_score(bad, score)),
    }


def bootstrap(bad, statistic: Callable[[np.ndarray], float], n: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% interval for a statistic of row numbers. There is one answer per question, so rows are resampled."""
    bad = np.asarray(bad).astype(bool)
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < n:
        rows = rng.integers(0, len(bad), len(bad))
        if bad[rows].any() and not bad[rows].all():
            values.append(statistic(rows))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def gap(bad, score, baseline, share: float = 0.2, n: int = 2000) -> Dict[str, float]:
    """How many more bad answers *score* finds than *baseline*, on the same answers."""
    bad, score, baseline = np.asarray(bad), np.asarray(score), np.asarray(baseline)
    diff = lambda r: recall_at(bad[r], score[r], share) - recall_at(bad[r], baseline[r], share)
    low, high = bootstrap(bad, diff, n)
    return {"gap": diff(np.arange(len(bad))), "low": low, "high": high}
