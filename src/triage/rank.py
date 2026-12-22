"""Ways to rank answers for a person to read. A higher score means read it sooner."""

import gzip
import json
from pathlib import Path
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
FOLDS = 5


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def word_model():
    """Learns which words and word pairs show up in bad answers and in the questions behind them."""
    words = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2))
    return make_pipeline(words, LogisticRegression(max_iter=2000, class_weight="balanced"))


def replies(split: str, folder: str = "data/real") -> pd.DataFrame:
    """Saved model replies, turned into two numbers per answer. Higher means riskier."""
    def read(name):
        with gzip.open(f"{folder}/{name}_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    rows = read("replies")
    df = pd.DataFrame({
        "judge": [yes_margin(r["judge"]) for r in rows],
        "repeat": [-yes_margin(r["compare"]) for r in rows],
        "judge_seconds": [r["judge_seconds"] for r in rows],
        "repeat_seconds": [r["repeat_seconds"] + r["compare_seconds"] for r in rows],
    }, index=[r["row"] for r in rows])
    if Path(f"{folder}/big_judge_{split}.jsonl.gz").exists():
        big = read("big_judge")
        index = [r["row"] for r in big]
        df["big_judge"] = pd.Series([yes_margin(r["first_word"]) for r in big], index=index)
        df["big_judge_seconds"] = pd.Series([r["seconds"] for r in big], index=index)
    return df


def version_one(features: pd.DataFrame) -> np.ndarray:
    """Version 1, trained on its synthetic answers, scoring real ones. Text features only."""
    old = pd.read_csv("data/processed/features_dataset.csv")
    fitted = model().fit(old[TEXT_COLS].to_numpy(float), detection.is_bad(old.quality_label))
    return fitted.predict_proba(features[TEXT_COLS].to_numpy(float))[:, 1]


def out_of_fold(X: np.ndarray, bad: np.ndarray, seed: int = 0) -> np.ndarray:
    """Score each answer with a model that was not trained on it."""
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    return cross_val_predict(model(), X, bad, cv=folds, method="predict_proba")[:, 1]


def disputed(df: pd.DataFrame) -> pd.Series:
    """Answers where all three checks disagree with the human label. The label is never changed."""
    checks = df[["repeat", "judge", "big_judge"]]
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


def scores(train: pd.DataFrame, test: pd.DataFrame = None) -> Dict[str, np.ndarray]:
    """Every ranking. With no *test*, each answer in *train* is scored by a model that never saw it."""
    df = train if test is None else test
    checks = [c for c in ("repeat", "judge", "big_judge") if c in df]
    sets = {
        "Words, text features": CHEAP_COLS,
        "Words, text features, small judge": CHEAP_COLS + ["judge"],
        "Words, text features, repeat check": CHEAP_COLS + ["repeat"],
        "Words, text features, all checks": CHEAP_COLS + checks,
    }
    if "big_judge" in checks:
        sets["Words, text features, big judge"] = CHEAP_COLS + ["big_judge"]

    if test is None:
        joined = {name: np.zeros(len(train)) for name in ["words", *sets]}
        for fit, held in StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(train, train.bad):
            for name, score in combine(train.iloc[fit], train.iloc[held], sets).items():
                joined[name][held] = score
        cheap = {name: out_of_fold(train[cols].to_numpy(float), train.bad.to_numpy())
                 for name, cols in (("text", TEXT_COLS), ("stock", CHEAP_COLS))}
    else:
        joined = combine(train, test, sets)
        cheap = {name: model().fit(train[cols].to_numpy(float), train.bad).predict_proba(test[cols].to_numpy(float))[:, 1]
                 for name, cols in (("text", TEXT_COLS), ("stock", CHEAP_COLS))}

    out = {
        "Random": np.zeros(len(df)),
        "Longest first": df.response_length.to_numpy(float),
        "Version 1 detector": version_one(df),
        "Text features": cheap["text"],
        "Text features and stock phrases": cheap["stock"],
        "Words": joined.pop("words"),
        "Repeat check alone": df.repeat.to_numpy(float),
        "Small judge alone": df.judge.to_numpy(float),
    }
    if "big_judge" in checks:
        out["Big judge alone"] = df.big_judge.to_numpy(float)
    return {**out, **joined}
