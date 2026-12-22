"""Real ChatGPT answers with human labels, the fixed split, and the text features."""

import contextlib
import hashlib
import io

import numpy as np
import pandas as pd

from src.features import extract_all_features

ANSWERS = "data/real/halueval_general.csv.gz"

# The version 1 features that read only the text. The other seven are the subject
# and the difficulty, which real answers don't come with.
TEXT_COLS = [
    "response_length", "prompt_length", "length_ratio", "word_count",
    "keyword_overlap_ratio", "hedge_word_count", "negation_count",
    "contains_numeric", "flesch_reading_ease",
]

# ChatGPT's stock phrases when it refuses or apologizes.
STOCK_PHRASES = r"i'm sorry|i am sorry|as an ai|i cannot|i can't|i don't have"


def _key(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().lower().encode("utf-8")).hexdigest()


def load(path: str = ANSWERS) -> pd.DataFrame:
    """All answers, with a split that depends only on the question.

    Rows come back in hash order. That is a fixed random order, so the first N
    rows of a split are a fair sample of it.
    """
    df = pd.read_csv(path, keep_default_na=False)
    key = df.prompt.map(_key)
    df["split"] = np.where(key.map(lambda k: int(k, 16) % 2) == 0, "dev", "test")
    return df.assign(key=key).sort_values("key").drop(columns="key").reset_index(drop=True)


def text_features(df: pd.DataFrame) -> pd.DataFrame:
    """The nine text features, plus whether the answer uses a stock phrase."""
    rows = pd.DataFrame({
        "record_id": range(len(df)), "prompt_id": range(len(df)),
        "prompt": df.prompt.to_numpy(), "response": df.response.to_numpy(),
        "response_length": df.response.str.len().to_numpy(),
        "quality_label": "", "quality_score": 0.0,
        "domain": "science", "complexity": "low",  # filled in to satisfy version 1, never used
    })
    with contextlib.redirect_stdout(io.StringIO()):
        out = extract_all_features(rows)[TEXT_COLS].astype(float)
    out["stock_phrase"] = rows.response.str.contains(STOCK_PHRASES, case=False, regex=True).astype(float)
    return out.set_axis(df.index)
