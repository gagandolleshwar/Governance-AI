"""Ways to rank answers for a person to read. A higher score means read it sooner."""

import gzip
import json
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import detection
from src.triage.data import TEXT_COLS
from src.triage.local_model import yes_margin

BASELINE_COLS = TEXT_COLS + ["stock_phrase"]
MODEL_COLS = ["repeat", "judge"]
ALL_COLS = BASELINE_COLS + MODEL_COLS
FOLDS = 5


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def replies(split: str, folder: str = "data/real") -> pd.DataFrame:
    """Saved model replies, turned into two numbers per answer. Higher means riskier."""
    with gzip.open(f"{folder}/replies_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return pd.DataFrame({
        "judge": [yes_margin(r["judge"]) for r in rows],
        "repeat": [-yes_margin(r["compare"]) for r in rows],
        "judge_seconds": [r["judge_seconds"] for r in rows],
        "repeat_seconds": [r["repeat_seconds"] + r["compare_seconds"] for r in rows],
    }, index=[r["row"] for r in rows])


def version_one(features: pd.DataFrame) -> np.ndarray:
    """Version 1, trained on its synthetic answers, scoring real ones. Text features only."""
    old = pd.read_csv("data/processed/features_dataset.csv")
    fitted = model().fit(old[TEXT_COLS].to_numpy(float), detection.is_bad(old.quality_label))
    return fitted.predict_proba(features[TEXT_COLS].to_numpy(float))[:, 1]


def out_of_fold(X: np.ndarray, bad: np.ndarray, seed: int = 0) -> np.ndarray:
    """Score each answer with a model that was not trained on it."""
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    return cross_val_predict(model(), X, bad, cv=folds, method="predict_proba")[:, 1]


def judge_only_the_riskiest(first: np.ndarray, second: np.ndarray, share: float) -> np.ndarray:
    """Use the costly score for the riskiest *share* by the cheap score. The rest stay below them."""
    top = np.argsort(np.argsort(-first, kind="stable"), kind="stable") < round(share * len(first))
    to_rank = lambda s: pd.Series(s).rank().to_numpy() / (len(s) + 1)
    return np.where(top, 1 + to_rank(second), to_rank(first))


def scores(train: pd.DataFrame, test: pd.DataFrame = None) -> Dict[str, np.ndarray]:
    """Every ranking. With no *test*, each answer in *train* is scored out of fold."""
    df = train if test is None else test

    def learned(cols):
        if test is None:
            return out_of_fold(train[cols].to_numpy(float), train.bad.to_numpy())
        fitted = model().fit(train[cols].to_numpy(float), train.bad.to_numpy())
        return fitted.predict_proba(test[cols].to_numpy(float))[:, 1]

    text, full = learned(BASELINE_COLS), learned(ALL_COLS)
    return {
        "Random": np.zeros(len(df)),
        "Longest first": df.response_length.to_numpy(float),
        "Version 1 detector": version_one(df),
        "Text features": learned(TEXT_COLS),
        "Text and stock phrases": text,
        "Repeat check": df.repeat.to_numpy(float),
        "Blind judge": df.judge.to_numpy(float),
        "Text and blind judge": learned(BASELINE_COLS + ["judge"]),
        "Everything": full,
        "Everything, models on the riskiest half": judge_only_the_riskiest(text, full, 0.5),
    }
