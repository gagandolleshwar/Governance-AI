"""Ways to rank answers for a person to read. A higher score means read it sooner."""

import gzip
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import detection
from src.triage.data import TEXT_COLS
from src.triage.local_model import yes_margin

CHEAP_COLS = TEXT_COLS + ["stock_phrase"]
CHECKS = ["repeat", "judge", "big_judge"]
FOLDS = 5


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def word_model():
    """Learns which words and word pairs show up in bad answers and in the questions behind them."""
    words = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2))
    return make_pipeline(words, LogisticRegression(max_iter=2000, class_weight="balanced"))


def replies(split: str, folder: str = "data/real") -> pd.DataFrame:
    """Saved model replies, turned into one number per check. Higher means riskier."""
    def read(name):
        with gzip.open(f"{folder}/{name}_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    rows, big = read("replies"), read("big_judge")
    checks = pd.DataFrame({
        "judge": [yes_margin(r["judge"]) for r in rows],
        "repeat": [-yes_margin(r["compare"]) for r in rows],
        "judge_seconds": [r["judge_seconds"] for r in rows],
        "repeat_seconds": [r["repeat_seconds"] + r["compare_seconds"] for r in rows],
    }, index=[r["row"] for r in rows])
    return checks.join(pd.DataFrame({
        "big_judge": [yes_margin(r["first_word"]) for r in big],
        "big_judge_seconds": [r["seconds"] for r in big],
    }, index=[r["row"] for r in big]), how="outer")


def version_one(features: pd.DataFrame) -> np.ndarray:
    """Version 1, trained on its synthetic answers, scoring real ones. Text features only."""
    old = pd.read_csv("data/processed/features_dataset.csv")
    fitted = model().fit(old[TEXT_COLS].to_numpy(float), detection.is_bad(old.quality_label))
    return fitted.predict_proba(features[TEXT_COLS].to_numpy(float))[:, 1]


def disputed(df: pd.DataFrame) -> pd.Series:
    """Answers where all three checks disagree with the human label. The label is never changed."""
    checks = df[CHECKS]
    return (checks > 0).all(axis=1) & (df.bad == 0) | (checks < 0).all(axis=1) & (df.bad == 1)


def combine(train: pd.DataFrame, test: pd.DataFrame, sets: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
    """Fit on *train*, score *test*. Each set of columns is joined with the word model's score.

    The word score for the training rows is made out of fold. Without that, the
    last model would trust the words far too much.
    """
    bad = train.bad.to_numpy()
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=1)
    seen = cross_val_predict(word_model(), text(train), bad, cv=folds, method="decision_function")
    new = word_model().fit(text(train), bad).decision_function(text(test))
    out = {"words": new}
    for name, cols in sets.items():
        fitted = model().fit(np.column_stack([train[cols].to_numpy(float), seen]), bad)
        out[name] = fitted.predict_proba(np.column_stack([test[cols].to_numpy(float), new]))[:, 1]
    return out


def text(df: pd.DataFrame) -> np.ndarray:
    return (df.prompt + "\n" + df.response).to_numpy()


SETS = {
    "Words, text features": CHEAP_COLS,
    "Words, text features, repeat check": CHEAP_COLS + ["repeat"],
    "Words, text features, small judge": CHEAP_COLS + ["judge"],
    "Words, text features, big judge": CHEAP_COLS + ["big_judge"],
    "Words, text features, all checks": CHEAP_COLS + CHECKS,
}


def fixed_scores(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Rankings that learn nothing from the real labels."""
    return {
        "Random": np.zeros(len(df)),
        "Longest first": df.response_length.to_numpy(float),
        "Version 1 detector": version_one(df),
        "Repeat check alone": df.repeat.to_numpy(float),
        "Small judge alone": df.judge.to_numpy(float),
        "Big judge alone": df.big_judge.to_numpy(float),
    }


def learned_scores(train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Rankings that learn from *train*, scoring *test*."""
    def fit(cols):
        fitted = model().fit(train[cols].to_numpy(float), train.bad)
        return fitted.predict_proba(test[cols].to_numpy(float))[:, 1]

    joined = combine(train, test, SETS)
    return {
        "Text features": fit(TEXT_COLS),
        "Text features and stock phrases": fit(CHEAP_COLS),
        "Words": joined.pop("words"),
        **joined,
    }


def held_out_scores(df: pd.DataFrame, seed: int) -> Dict[str, np.ndarray]:
    """The same rankings when there is only one half: each answer is scored by a model that never saw it."""
    out = {}
    for fit, held in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(df, df.bad):
        for name, score in learned_scores(df.iloc[fit], df.iloc[held]).items():
            out.setdefault(name, np.zeros(len(df)))[held] = score
    return out
