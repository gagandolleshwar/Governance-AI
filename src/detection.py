"""Prompt-grouped evaluation and the detection view.

Every prompt has four answers, one per quality label. If those answers are split
row by row, almost every test answer has a sibling in training. Here all four
answers to a prompt always stay on the same side of a split, and every scaler or
PCA is fitted on training rows only.
"""

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.models import FEATURE_COLS

LABELS: List[str] = ["correct", "incorrect", "needs_review", "partial"]
FLAG_LABELS: List[str] = ["incorrect", "needs_review"]
LENGTH_COLS: List[str] = ["response_length", "word_count", "length_ratio"]
SEED = 42
N_SPLITS = 5
N_PCA = 138
ALPHAS = [1, 10, 100, 1000]  # larger means stronger regularization


# ── Models ─────────────────────────────────────────────────────────────────

def logistic(pca_cols: slice = None):
    """Scaled logistic regression, with optional PCA on some columns."""
    steps = []
    if pca_cols is not None:
        steps.append(
            ColumnTransformer(
                [("pca", PCA(N_PCA, random_state=SEED), pca_cols)],
                remainder="passthrough",
            )
        )
    steps += [StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)]
    return make_pipeline(*steps)


def svm():
    return make_pipeline(StandardScaler(), SVC(random_state=SEED))


def forest():
    return RandomForestClassifier(100, random_state=SEED)


def majority():
    return DummyClassifier(strategy="most_frequent")


# ── Splits ─────────────────────────────────────────────────────────────────

def make_folds(
    y: np.ndarray, groups: np.ndarray, seed: int = SEED, by_prompt: bool = True
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Five folds. With *by_prompt*, no prompt is in both train and test."""
    rows = np.zeros(len(y))
    if by_prompt:
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        return list(cv.split(rows, y, groups))
    return list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(rows, y))


def fit(model, X, y, groups, tune: bool = False):
    """Fit *model*. With *tune*, first pick the regularization strength of a
    logistic regression, using prompt-grouped folds inside the given rows only."""
    if not tune:
        return model.fit(X, y)
    search = GridSearchCV(
        model, {"logisticregression__alpha": ALPHAS},
        scoring="f1_weighted", cv=StratifiedGroupKFold(3, shuffle=True, random_state=SEED),
    )
    return search.fit(X, y, groups=groups)


def _fold_f1(model, X, y, groups, tr, te, tune) -> float:
    fitted = fit(model, X[tr], y[tr], groups[tr], tune)
    return f1_score(y[te], fitted.predict(X[te]), average="weighted")


def cv_f1(
    make_model: Callable, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    by_prompt: bool, seeds: Tuple[int, ...] = (0, 1, 2), tune: bool = False,
) -> Tuple[float, float]:
    """Mean and standard deviation of weighted F1 over folds and seeds."""
    scores = Parallel(n_jobs=-1)(
        delayed(_fold_f1)(make_model(), X, y, groups, tr, te, tune)
        for seed in seeds
        for tr, te in make_folds(y, groups, seed, by_prompt)
    )
    return float(np.mean(scores)), float(np.std(scores))


def heldout_proba(
    make_model: Callable, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    seed: int = SEED, tune: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict every row with a model that never saw its prompt.

    Returns the class probabilities (columns follow LABELS) and the fold number.
    """
    proba = np.zeros((len(y), len(LABELS)))
    fold = np.zeros(len(y), dtype=int)
    for i, (tr, te) in enumerate(make_folds(y, groups, seed)):
        model = fit(make_model(), X[tr], y[tr], groups[tr], tune)
        proba[te] = model.predict_proba(X[te])
        fold[te] = i
    return proba, fold


# ── Detection view ─────────────────────────────────────────────────────────
# A flag means "send this answer to a person". The positive class is an answer
# whose label is incorrect or needs_review.

def is_bad(labels) -> np.ndarray:
    return np.isin(np.asarray(labels), FLAG_LABELS)


def flag_score(proba: np.ndarray) -> np.ndarray:
    """Probability that an answer is incorrect or needs review."""
    return proba[:, [LABELS.index(name) for name in FLAG_LABELS]].sum(axis=1)


def rates_at(labels: np.ndarray, score: np.ndarray, threshold: float) -> Dict[str, float]:
    """Precision, recall and false positive rates when score >= threshold is flagged."""
    labels, flagged, bad = np.asarray(labels), score >= threshold, is_bad(labels)
    share = lambda part: float(part.mean()) if part.size else float("nan")
    return {
        "threshold": float(threshold),
        "flagged": int(flagged.sum()),
        "precision": share(bad[flagged]),
        "recall": share(flagged[bad]),
        "fpr": share(flagged[~bad]),
        "fpr_correct": share(flagged[labels == "correct"]),
        "fpr_partial": share(flagged[labels == "partial"]),
    }


def calibration_table(bad: np.ndarray, score: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Compare the mean score with the real bad rate in equal-width bins."""
    which = np.clip((score * bins).astype(int), 0, bins - 1)
    rows = [
        {
            "bin": f"{b / bins:.1f} to {(b + 1) / bins:.1f}",
            "answers": int((which == b).sum()),
            "mean_score": float(score[which == b].mean()),
            "actual_rate": float(bad[which == b].mean()),
        }
        for b in range(bins)
        if (which == b).any()
    ]
    return pd.DataFrame(rows)


def expected_calibration_error(bad: np.ndarray, score: np.ndarray) -> float:
    t = calibration_table(bad, score)
    return float((t.answers * (t.mean_score - t.actual_rate).abs()).sum() / t.answers.sum())


def tpr_at_fpr(bad: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(bad, score, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def summary(bad: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    return {
        "auc": float(roc_auc_score(bad, score)),
        "average_precision": float(average_precision_score(bad, score)),
        "brier": float(brier_score_loss(bad, score)),
        "ece": expected_calibration_error(bad, score),
        "tpr_at_5pct_fpr": tpr_at_fpr(bad, score, 0.05),
        "tpr_at_1pct_fpr": tpr_at_fpr(bad, score, 0.01),
    }


def threshold_for_fpr(bad: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold whose false positive rate is at most *max_fpr*."""
    good = np.sort(score[~bad])
    allowed = int(np.floor(max_fpr * len(good) + 1e-9))
    if allowed >= len(good):
        return 0.0
    return float(np.nextafter(good[len(good) - allowed - 1], np.inf))


def threshold_transfer(
    make_model: Callable, X: np.ndarray, y: np.ndarray, groups: np.ndarray, max_fpr: float
) -> pd.DataFrame:
    """Pick a threshold on training prompts, then measure it on held-out prompts.

    Choosing and measuring a threshold on the same answers makes it look better
    than it is, so the choice uses a second, inner set of prompt-grouped folds.
    """
    labels = np.array(LABELS)[y]
    rows = []
    for i, (tr, te) in enumerate(make_folds(y, groups)):
        inner, _ = heldout_proba(make_model, X[tr], y[tr], groups[tr])
        cut = threshold_for_fpr(is_bad(labels[tr]), flag_score(inner), max_fpr)
        proba = make_model().fit(X[tr], y[tr]).predict_proba(X[te])
        rows.append({"fold": i, "target_fpr": max_fpr, **rates_at(labels[te], flag_score(proba), cut)})
    return pd.DataFrame(rows)


def bootstrap_by_prompt(
    groups: np.ndarray, statistic: Callable[[np.ndarray], float], n: int = 1000, seed: int = 0
) -> Tuple[float, float]:
    """95% interval, resampling whole prompts because siblings are not independent."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = [
        statistic(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]))
        for _ in range(n)
    ]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
