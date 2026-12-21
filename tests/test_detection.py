import numpy as np
import pytest

from src import detection as det


@pytest.fixture
def data():
    """40 prompts with four answers each, one per label, like the real data."""
    groups = np.repeat(np.arange(40), 4)
    y = np.tile(np.arange(4), 40)
    X = np.random.default_rng(0).normal(size=(160, 3)) + y[:, None]
    return X, y, groups


def test_prompts_never_cross_a_split(data):
    _, y, groups = data
    folds = det.make_folds(y, groups)
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(y)))


def test_row_split_does_mix_prompts(data):
    _, y, groups = data
    train, test = det.make_folds(y, groups, by_prompt=False)[0]
    assert set(groups[train]) & set(groups[test])


def test_heldout_proba_covers_every_row(data):
    proba, fold = det.heldout_proba(det.logistic, *data)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert set(fold) == set(range(det.N_SPLITS))


def test_flag_score_adds_the_two_bad_labels():
    # columns are correct, incorrect, needs_review, partial
    assert det.flag_score(np.array([[0.1, 0.2, 0.3, 0.4]]))[0] == pytest.approx(0.5)


def test_rates_at_by_hand():
    labels = np.array(["correct", "correct", "partial", "incorrect", "needs_review"])
    rates = det.rates_at(labels, np.array([0.1, 0.9, 0.5, 0.8, 0.2]), 0.5)
    assert rates["flagged"] == 3  # a score equal to the threshold is flagged
    assert rates["precision"] == pytest.approx(1 / 3)
    assert rates["recall"] == 0.5
    assert rates["fpr"] == pytest.approx(2 / 3)
    assert rates["fpr_correct"] == 0.5
    assert rates["fpr_partial"] == 1.0


def test_rates_at_with_nothing_to_count():
    rates = det.rates_at(np.array(["correct"]), np.array([0.1]), 0.5)
    assert np.isnan(rates["precision"]) and np.isnan(rates["recall"])


def test_calibration_error():
    bad = np.array([True, False] * 50)
    assert det.expected_calibration_error(bad, np.full(100, 0.5)) == pytest.approx(0)
    assert det.expected_calibration_error(bad, np.full(100, 0.9)) == pytest.approx(0.4)


def test_scores_of_one_fall_in_the_last_bin():
    assert det.calibration_table(np.array([True]), np.array([1.0]))["bin"][0] == "0.9 to 1.0"


@pytest.mark.parametrize("max_fpr", [0.0, 0.05, 0.5, 1.0])
def test_threshold_respects_the_false_positive_limit(max_fpr):
    rng = np.random.default_rng(1)
    bad, score = rng.random(500) < 0.5, rng.random(500).round(2)  # rounding makes ties
    cut = det.threshold_for_fpr(bad, score, max_fpr)
    assert (score[~bad] >= cut).mean() <= max_fpr


def test_bootstrap_interval_contains_the_mean():
    groups = np.repeat(np.arange(50), 4)
    values = np.random.default_rng(2).normal(size=200)
    low, high = det.bootstrap_by_prompt(groups, lambda i: values[i].mean(), n=300)
    assert low < values.mean() < high
