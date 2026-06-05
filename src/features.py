"""
Phase 4 — Feature Extraction Module
=====================================

Extracts 16 numerical features from the master dataset for ML classification.
All functions follow the specifications in PROJECT_PHASES.md exactly.

Features:
    Group A (Text Length): response_length, prompt_length, length_ratio, word_count
    Group B (Semantic):    keyword_overlap_ratio
    Group C (Linguistic):  hedge_word_count, negation_count, contains_numeric
    Group D (Readability): flesch_reading_ease
    Group E (Domain):      domain_science, domain_math, domain_history, domain_general_knowledge
    Group F (Complexity):  complexity_low, complexity_medium, complexity_high

Input:  data/raw/master_dataset_1200records.csv
Output: data/processed/features_dataset.csv (1200 rows × 20 columns)
"""

import re
from typing import List

import pandas as pd
from textblob import TextBlob


# ─── Hedge and negation word lists (spec-defined) ───────────────────────────

HEDGE_WORDS: List[str] = [
    "might", "may", "could", "perhaps", "somewhat", "arguably",
    "likely", "seems", "tends", "generally", "often", "usually",
    "possibly", "presumably", "apparently",
]

NEGATION_WORDS: List[str] = [
    "not", "no", "never", "neither", "nor", "nothing", "nobody",
    "nowhere", "cannot", "can't", "don't", "doesn't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't",
]


# ═══════════════════════════════════════════════════════════════════════════
# Group A — Text Length Features
# ═══════════════════════════════════════════════════════════════════════════

def compute_response_length(response: str) -> int:
    """Return the character count of *response*.

    Already present in the master CSV; this function is used to
    re-compute and validate consistency.
    """
    if not isinstance(response, str):
        return 0
    return len(response)


def compute_prompt_length(prompt: str) -> int:
    """Return the character count of *prompt*."""
    if not isinstance(prompt, str):
        return 0
    return len(prompt)


def compute_length_ratio(response_length: int, prompt_length: int) -> float:
    """Compute how verbose the response is relative to the prompt.

    Formula: response_length / (prompt_length + 1e-6)
    The epsilon prevents division by zero.
    """
    return response_length / (prompt_length + 1e-6)


def compute_word_count(response: str) -> int:
    """Return the number of whitespace-delimited words in *response*.

    Splits on whitespace; does NOT strip punctuation.
    """
    if not isinstance(response, str) or response.strip() == "":
        return 0
    return len(response.split())


# ═══════════════════════════════════════════════════════════════════════════
# Group B — Semantic Relevance Features
# ═══════════════════════════════════════════════════════════════════════════

def compute_keyword_overlap_ratio(prompt: str, response: str) -> float:
    """Fraction of prompt words that also appear in the response.

    Algorithm:
        prompt_words   = set(prompt.lower().split())
        response_words = set(response.lower().split())
        overlap        = len(prompt_words & response_words)
        ratio          = overlap / (len(prompt_words) + 1e-6)

    No stopword removal — intentional per spec.
    """
    if not isinstance(prompt, str) or not isinstance(response, str):
        return 0.0

    prompt_words = set(prompt.lower().split())
    response_words = set(response.lower().split())
    overlap = len(prompt_words & response_words)
    return overlap / (len(prompt_words) + 1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# Group C — Linguistic Style Features
# ═══════════════════════════════════════════════════════════════════════════

def compute_hedge_word_count(response: str) -> int:
    """Count uncertainty / hedging words in *response*.

    Uses case-insensitive substring matching against individual
    response words.
    """
    if not isinstance(response, str) or response.strip() == "":
        return 0

    response_words = response.lower().split()
    count = 0
    for word in response_words:
        for hedge in HEDGE_WORDS:
            if hedge in word:
                count += 1
                break  # count each response word at most once
    return count


def compute_negation_count(response: str) -> int:
    """Count negation words in *response*.

    Uses case-insensitive matching.
    """
    if not isinstance(response, str) or response.strip() == "":
        return 0

    response_words = response.lower().split()
    count = 0
    for word in response_words:
        for neg in NEGATION_WORDS:
            if neg in word:
                count += 1
                break  # count each response word at most once
    return count


def compute_contains_numeric(response: str) -> int:
    """Return 1 if the response contains any digit, else 0."""
    if not isinstance(response, str):
        return 0
    return int(bool(re.search(r'\d', response)))


# ═══════════════════════════════════════════════════════════════════════════
# Group D — Readability
# ═══════════════════════════════════════════════════════════════════════════

def _count_syllables(word: str) -> int:
    """Estimate syllable count for a single word using a vowel-group heuristic."""
    word = word.lower().strip()
    if not word:
        return 1

    # Count vowel groups
    count = len(re.findall(r'[aeiouy]+', word))

    # Minimum 1 syllable per word
    return max(count, 1)


def compute_flesch_reading_ease(response: str) -> float:
    """Compute the Flesch Reading Ease score for *response*.

    Formula: 206.835 - 1.015 * (words/sentences) - 84.6 * (syllables/words)

    Uses TextBlob for sentence / word tokenization and a vowel-group
    heuristic for syllable counting.

    Edge cases:
        - If sentences == 0 or words == 0 → return 50.0 (neutral default)
        - Final score is clipped to [0.0, 100.0]
    """
    if not isinstance(response, str) or response.strip() == "":
        return 50.0

    blob = TextBlob(response)
    sentences = blob.sentences
    words = blob.words

    num_sentences = len(sentences)
    num_words = len(words)

    if num_sentences == 0 or num_words == 0:
        return 50.0

    total_syllables = sum(_count_syllables(w) for w in words)

    score = (
        206.835
        - 1.015 * (num_words / num_sentences)
        - 84.6 * (total_syllables / num_words)
    )

    # Clip to valid range
    return float(max(0.0, min(100.0, score)))


# ═══════════════════════════════════════════════════════════════════════════
# Group E — Domain One-Hot Encoding
# ═══════════════════════════════════════════════════════════════════════════

def encode_domain(df: pd.DataFrame) -> pd.DataFrame:
    """Add four one-hot domain columns to *df*.

    Columns: domain_science, domain_math, domain_history,
             domain_general_knowledge

    Each row sums to exactly 1.
    """
    df = df.copy()
    df["domain_science"] = (df["domain"] == "science").astype(int)
    df["domain_math"] = (df["domain"] == "math").astype(int)
    df["domain_history"] = (df["domain"] == "history").astype(int)
    df["domain_general_knowledge"] = (df["domain"] == "general_knowledge").astype(int)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Group F — Complexity One-Hot Encoding
# ═══════════════════════════════════════════════════════════════════════════

def encode_complexity(df: pd.DataFrame) -> pd.DataFrame:
    """Add three one-hot complexity columns to *df*.

    Columns: complexity_low, complexity_medium, complexity_high

    Each row sums to exactly 1.
    """
    df = df.copy()
    df["complexity_low"] = (df["complexity"] == "low").astype(int)
    df["complexity_medium"] = (df["complexity"] == "medium").astype(int)
    df["complexity_high"] = (df["complexity"] == "high").astype(int)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Master Extraction Pipeline
# ═══════════════════════════════════════════════════════════════════════════

def extract_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run full feature extraction pipeline and return the output DataFrame.

    Input : raw master DataFrame (1200 rows × 10 columns)
    Output: features DataFrame (1200 rows × 20 columns)
            Columns: record_id, prompt_id, quality_label, quality_score
                     + 16 feature columns (no NaN values)

    Raises ValueError if input shape or required columns are unexpected.
    """
    required_cols = {
        "record_id", "prompt_id", "prompt", "response", "domain",
        "complexity", "quality_label", "quality_score", "response_length",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("▸ Starting feature extraction on {0} rows …".format(len(df)))

    # --- Group A: Text Length ------------------------------------------------
    print("  ◦ Group A  — text length features")
    response_length_recomputed = df["response"].apply(compute_response_length)

    # Validate existing response_length matches recomputation
    mismatch = (response_length_recomputed != df["response_length"]).sum()
    if mismatch > 0:
        print(f"    ⚠ {mismatch} response_length mismatches detected — using recomputed values")

    prompt_length = df["prompt"].apply(compute_prompt_length)
    length_ratio = pd.Series(
        [compute_length_ratio(rl, pl) for rl, pl in zip(response_length_recomputed, prompt_length)],
        index=df.index,
    )
    word_count = df["response"].apply(compute_word_count)

    # --- Group B: Semantic Relevance -----------------------------------------
    print("  ◦ Group B  — keyword overlap ratio")
    keyword_overlap_ratio = pd.Series(
        [compute_keyword_overlap_ratio(p, r) for p, r in zip(df["prompt"], df["response"])],
        index=df.index,
    )

    # --- Group C: Linguistic Style -------------------------------------------
    print("  ◦ Group C  — hedge words, negations, numeric flag")
    hedge_word_count = df["response"].apply(compute_hedge_word_count)
    negation_count = df["response"].apply(compute_negation_count)
    contains_numeric = df["response"].apply(compute_contains_numeric)

    # --- Group D: Readability ------------------------------------------------
    print("  ◦ Group D  — Flesch Reading Ease (this may take a moment)")
    flesch_reading_ease = df["response"].apply(compute_flesch_reading_ease)

    # --- Assemble core feature columns first ---------------------------------
    out = pd.DataFrame({
        "record_id": df["record_id"].values,
        "prompt_id": df["prompt_id"].values,
        "quality_label": df["quality_label"].values,
        "quality_score": df["quality_score"].values,
        "response_length": response_length_recomputed.values,
        "prompt_length": prompt_length.values,
        "length_ratio": length_ratio.values,
        "word_count": word_count.values,
        "keyword_overlap_ratio": keyword_overlap_ratio.values,
        "hedge_word_count": hedge_word_count.values,
        "negation_count": negation_count.values,
        "contains_numeric": contains_numeric.values,
        "flesch_reading_ease": flesch_reading_ease.values,
    })

    # --- Group E: Domain encoding (needs original domain column temporarily) --
    print("  ◦ Group E  — domain one-hot encoding")
    out["domain"] = df["domain"].values
    out = encode_domain(out)
    out.drop(columns=["domain"], inplace=True)

    # --- Group F: Complexity encoding ----------------------------------------
    print("  ◦ Group F  — complexity one-hot encoding")
    out["complexity"] = df["complexity"].values
    out = encode_complexity(out)
    out.drop(columns=["complexity"], inplace=True)

    print("✔ Feature extraction complete — shape: {0}".format(out.shape))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def validate_features(df_out: pd.DataFrame, df_raw: pd.DataFrame) -> None:
    """Run the full validation checklist from PROJECT_PHASES.md.

    Raises AssertionError with a descriptive message on failure.
    """
    print("\n▸ Running validation checklist …")

    assert len(df_out) == 1200, \
        f"Row count mismatch: expected 1200, got {len(df_out)}"

    assert df_out.isnull().sum().sum() == 0, \
        f"NaN values found:\n{df_out.isnull().sum()[df_out.isnull().sum() > 0]}"

    # Validate response_length against raw recomputation
    recomputed = df_raw["response"].str.len()
    assert (df_out["response_length"].values == recomputed.values).all(), \
        "response_length does not match re-computation from raw response text"

    assert df_out["length_ratio"].between(0, 1000).all(), \
        "length_ratio out of expected range [0, 1000]"

    assert df_out["keyword_overlap_ratio"].between(0, 1).all(), \
        "keyword_overlap_ratio out of expected range [0, 1]"

    assert df_out["flesch_reading_ease"].between(0, 100).all(), \
        "flesch_reading_ease out of expected range [0, 100]"

    domain_cols = ["domain_science", "domain_math", "domain_history", "domain_general_knowledge"]
    assert df_out[domain_cols].sum(axis=1).eq(1).all(), \
        "domain one-hot encoding error — rows do not sum to 1"

    complexity_cols = ["complexity_low", "complexity_medium", "complexity_high"]
    assert df_out[complexity_cols].sum(axis=1).eq(1).all(), \
        "complexity one-hot encoding error — rows do not sum to 1"

    # Verify column count
    assert df_out.shape[1] == 20, \
        f"Expected 20 columns, got {df_out.shape[1]}: {list(df_out.columns)}"

    print("✔ All validation checks passed!")
