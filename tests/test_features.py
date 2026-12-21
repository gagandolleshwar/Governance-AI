import pandas as pd
import pytest

from src.features import (
    compute_flesch_reading_ease,
    compute_hedge_word_count,
    compute_negation_count,
    extract_all_features,
    tokenize,
)
from tests.conftest import ROOT


@pytest.mark.parametrize("text, expected", [
    ("Economic growth is enough for the north now.", 0),  # used to count four times
    ("No, it is not true.", 2),
    ("It can't happen.", 1),
    ("It can’t happen.", 1),  # curly apostrophe
    ("NEVER!", 1),
    ("", 0),
])
def test_negations_are_whole_words(text, expected):
    assert compute_negation_count(text) == expected


def test_hedges_are_whole_words():
    assert compute_hedge_word_count("It might rain, perhaps.") == 2
    assert compute_hedge_word_count("The almighty king ruled.") == 0


def test_tokenize_drops_punctuation():
    assert tokenize("Hello, world! (2 times)") == ["hello", "world", "2", "times"]
    assert tokenize(None) == []


def test_reading_ease_is_bounded_and_ordered():
    easy = compute_flesch_reading_ease("The cat sat. The dog ran.")
    hard = compute_flesch_reading_ease("Institutional considerations necessitate interdisciplinary investigation.")
    assert 0 <= hard < easy <= 100
    assert compute_flesch_reading_ease("") == 50.0


def test_saved_features_match_the_code():
    raw = pd.read_csv(ROOT / "data/raw/master_dataset_1200records.csv")
    saved = pd.read_csv(ROOT / "data/processed/features_dataset.csv")
    pd.testing.assert_frame_equal(extract_all_features(raw), saved, check_dtype=False)
