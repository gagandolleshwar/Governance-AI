"""Scores one new answer: the chance that a person would call it bad, and why.

This is the cheap ranking from run_real.py: word counts and text features. It
does not call the judges, because the closed half did not clearly show that they
add anything, and they take about 34 seconds per answer.
"""

from threading import Lock
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.triage import data, rank


class Scorer:
    """Learns from the first half of the real answers, so the closed half stays unseen."""

    def __init__(self):
        train = data.load()
        train = train[train.split == "dev"]
        folds = StratifiedKFold(rank.FOLDS, shuffle=True, random_state=1)
        text, bad = rank.text(train), train.bad.to_numpy()
        seen = cross_val_predict(rank.word_model(), text, bad, cv=folds, method="decision_function")
        self.words = rank.word_model().fit(text, bad)
        features = data.text_features(train)[rank.CHEAP_COLS].to_numpy(float)
        self.names = self.words[0].get_feature_names_out()
        self.last = rank.model().fit(np.column_stack([features, seen]), bad)
        # Version 1's feature code prints as it runs, and hiding that is not safe in two threads at once.
        self._lock = Lock()

    def score(self, prompts: List[str], responses: List[str]) -> List[Dict]:
        """For each answer: *risk* from 0 to 1, and *reasons* as short lines of text."""
        df = pd.DataFrame({"prompt": prompts, "response": responses})
        if df.empty:
            return []
        with self._lock:
            features = data.text_features(df)
        text = rank.text(df)
        columns = np.column_stack([features[rank.CHEAP_COLS].to_numpy(float), self.words.decision_function(text)])
        risk = self.last.predict_proba(columns)[:, 1]
        return [
            {"risk": round(float(r), 4), "reasons": self._reasons(t, stock == 1)}
            for r, t, stock in zip(risk, text, features.stock_phrase)
        ]

    def _reasons(self, text: str, stock_phrase: bool, top: int = 5) -> List[str]:
        counts, model = self.words[0], self.words[-1]
        push = counts.transform([text]).multiply(model.coef_[0]).tocoo()
        words = [self.names[column] for value, column in sorted(zip(push.data, push.col), reverse=True) if value > 0]
        # Words like "the" count in the score, but they tell a reader nothing.
        words = [word for word in words if not ENGLISH_STOP_WORDS.issuperset(word.split())][:top]
        reasons = []
        if stock_phrase:
            reasons.append("It uses a stock phrase, such as \"I'm sorry\" or \"as an AI\".")
        if words:
            reasons.append("Words seen more often in bad answers or their questions: " + ", ".join(words) + ".")
        return reasons
