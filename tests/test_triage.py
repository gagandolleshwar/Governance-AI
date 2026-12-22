import string

import numpy as np
import pandas as pd
import pytest

from scripts import collect_signals
from src.triage import data, metrics, rank
from src.triage.local_model import yes_margin, yes_share


def test_reading_the_top_finds_what_is_there():
    bad = [1, 1, 0, 0, 0, 0, 0, 0, 1, 0]
    score = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    assert metrics.recall_at(bad, score, 0.2) == pytest.approx(2 / 3)
    assert metrics.precision_at(bad, score, 0.2) == pytest.approx(1.0)


def test_a_score_that_says_nothing_equals_reading_at_random():
    bad = np.array([1] * 18 + [0] * 82)
    assert metrics.recall_at(bad, np.zeros(100), 0.2) == pytest.approx(0.2)
    assert metrics.recall_at(bad[::-1], np.zeros(100), 0.2) == pytest.approx(0.2)


def test_ties_at_the_cut_do_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    bad, score = rng.random(200) < 0.2, rng.integers(0, 4, 200)
    shuffled = rng.permutation(200)
    assert metrics.recall_at(bad, score) == pytest.approx(metrics.recall_at(bad[shuffled], score[shuffled]))


def test_yes_no_labels_can_be_integers_or_booleans():
    bad, score = np.array([1, 0, 1, 0, 0]), np.arange(5)
    assert metrics.summary(bad, score) == metrics.summary(bad.astype(bool), score)


@pytest.mark.parametrize("bad, score", [([1, 0], [1]), ([1, 0], [np.nan, 1]), ([0, 0], [1, 2])])
def test_unusable_input_is_refused(bad, score):
    with pytest.raises(ValueError):
        metrics.recall_at(bad, score)


def test_the_gap_between_a_score_and_itself_is_zero():
    rng = np.random.default_rng(1)
    bad, score = rng.random(300) < 0.2, rng.random(300)
    assert metrics.gap(bad, score, score, n=50) == {"gap": 0.0, "low": 0.0, "high": 0.0}


def test_real_answers_are_complete_and_split_by_question():
    df = data.load()
    assert (len(df), int(df.bad.sum())) == (4507, 815)
    assert df.split.value_counts().to_dict() == {"test": 2294, "dev": 2213}
    assert df.prompt.str.strip().str.lower().is_unique
    assert (df.response.str.len() > 0).all()


def test_text_features_line_up_with_the_answers():
    df = data.load().iloc[5:25]
    X = data.text_features(df)
    assert X.index.equals(df.index) and not X.isna().any().any()
    assert (X.response_length == df.response.str.len()).all()


def test_yes_share_reads_only_yes_and_no():
    words = [{"token": "Yes", "logprob": np.log(0.6)}, {"token": " no", "logprob": np.log(0.2)},
             {"token": "Maybe", "logprob": np.log(0.2)}]
    assert yes_share(words) == pytest.approx(0.75)
    assert yes_share([{"token": "Maybe", "logprob": 0.0}]) is None


def test_models_never_get_the_label():
    """The prompts take the question, the answer and the repeats, and nothing else."""
    fields = lambda text: {name for _, name, _, _ in string.Formatter().parse(text) if name}
    assert fields(collect_signals.JUDGE) == {"prompt", "response"}
    assert fields(collect_signals.COMPARE) == {"prompt", "response", "others"}


def test_yes_margin_keeps_the_order_when_the_chance_is_rounded_away():
    sure = [{"token": "Yes", "logprob": -0.0}, {"token": "No", "logprob": -20.0}]
    less_sure = [{"token": "Yes", "logprob": -0.0}, {"token": "No", "logprob": -12.0}]
    assert yes_margin(sure) > yes_margin(less_sure) > 0
    assert yes_margin([{"token": "No", "logprob": -0.0}, {"token": "Maybe", "logprob": -9.0}]) == -9.0
    assert yes_margin([{"token": "Maybe", "logprob": 0.0}]) == 0.0


def test_out_of_fold_scores_do_not_leak_the_label():
    """Random features must score like a coin flip. Scoring on the training rows would not."""
    rng = np.random.default_rng(0)
    X, bad = rng.normal(size=(300, 60)), rng.random(300) < 0.3
    seen = rank.model().fit(X, bad).predict_proba(X)[:, 1]
    unseen = rank.out_of_fold(X, bad)
    assert metrics.summary(bad, seen)["auc"] > 0.75
    assert metrics.summary(bad, unseen)["auc"] < 0.6


def test_replies_with_odd_line_breaks_are_read_whole(tmp_path):
    path = tmp_path / "repeat_dev.jsonl"
    path.write_text('{"row": 1, "samples": ["a\u2028b"]}\n{"row": 2, "samples": ["c"]}\n', encoding="utf-8")
    assert collect_signals.read(path) == {1: {"row": 1, "samples": ["a\u2028b"]}, 2: {"row": 2, "samples": ["c"]}}


def test_disputed_needs_every_check_to_disagree_with_the_label():
    df = pd.DataFrame({"repeat": [1, 1, -1, -1, 1], "judge": [2, 2, -2, -2, 2],
                       "big_judge": [3, 3, -3, -3, -3], "bad": [0, 1, 1, 0, 0]})
    assert rank.disputed(df).tolist() == [True, False, True, False, False]
