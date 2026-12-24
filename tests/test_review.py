import random

import pytest

from src.review import demo, store
from src.review.scorer import Scorer
from src.triage import data, metrics, rank


@pytest.fixture(scope="session")
def scorer():
    return Scorer()


@pytest.fixture
def log(tmp_path):
    return store.Store(str(tmp_path / "review.db"))


def scored(risks):
    return [{"prompt": f"q{i}", "response": f"a{i}", "risk": r, "reasons": []} for i, r in enumerate(risks)]


def test_the_scorer_gives_the_same_scores_as_the_study(scorer):
    df = data.load()
    df = df.join(data.text_features(df))
    dev, test = df[df.split == "dev"], df[df.split == "test"]
    study = rank.combine(dev, test, {"cheap": rank.CHEAP_COLS})["cheap"]
    ours = [s["risk"] for s in scorer.score(list(test.prompt), list(test.response))]
    assert ours == pytest.approx(study, abs=1e-4)
    assert metrics.recall_at(test.bad, ours) == pytest.approx(0.4224, abs=0.003)


def test_the_scorer_explains_itself_and_handles_odd_text(scorer):
    sorry, odd = scorer.score(["Who won the match?", "😀"], ["I'm sorry, as an AI I don't have that data.", "..."])
    assert "stock phrase" in sorry["reasons"][0]
    assert 0 <= odd["risk"] <= 1
    assert scorer.score([], []) == []


def test_the_queue_is_riskiest_first_with_random_checks_between(log):
    log.add(scored([i / 100 for i in range(100)]), "test", random.Random(1))
    df = log.answers()
    left = store.queue(df, 0.2)
    top = store.in_top(df, 0.2)
    risky = left[top[left.index]]
    assert risky.risk.tolist() == sorted(df.risk, reverse=True)[:20]
    assert left[~top[left.index]].random_check.all()
    assert not top[left.index].iloc[4] and top[left.index].iloc[:4].all()


def test_reading_in_order_reaches_the_random_checks_on_time(log):
    log.add(scored([i / 100 for i in range(100)]), "test", random.Random(1))
    planned = store.queue(log.answers(), 0.2).id.tolist()
    read = []
    while len(left := store.queue(log.answers(), 0.2)):
        read.append(int(left.id.iloc[0]))
        log.decide(read[-1], False)
    assert len(read) > 20 and read == planned


def test_a_decision_leaves_the_queue_and_can_be_changed_or_undone(log):
    first, second = log.add(scored([0.9, 0.8]), "test", random.Random(1))
    log.decide(first, bad=True, note="made up")
    assert store.queue(log.answers(), 1.0).id.tolist() == [second]
    log.decide(first, bad=False)
    assert log.answers().bad.tolist()[0] == 0
    log.undo(first)
    assert store.queue(log.answers(), 1.0).id.tolist() == [first, second]
    with pytest.raises(KeyError):
        log.decide(999, bad=True)


def test_what_the_score_misses_is_counted_only_from_random_checks_below_the_cut(log):
    log.add(scored([0.9, 0.8, 0.3, 0.2, 0.1]), "test", random.Random(1))
    with log._open() as db:
        db.execute("UPDATE answers SET random_check = (id IN (1, 4, 5))")
    for answer, bad in ((1, True), (3, True), (4, True), (5, False)):
        log.decide(answer, bad)
    s = store.summary(log.answers(), 0.4)
    assert (s["read"], s["bad"], s["random_read"], s["random_bad"]) == (4, 3, 2, 1)
    day = store.by_day(log.answers(), 0.4).iloc[0]
    assert (day.random_checks_read, day.random_checks_bad) == (2, 1)


def test_random_checks_are_a_tenth_of_answers_and_ignore_the_score(log):
    log.add(scored([0.01] * 5000), "low", random.Random(1))
    log.add(scored([0.99] * 5000), "high", random.Random(1))
    df = log.answers()
    low, high = (df[df.source == source].random_check.tolist() for source in ("low", "high"))
    assert low == high and sum(low) / 5000 == pytest.approx(0.1, abs=0.015)


def test_the_first_answer_is_always_in_the_queue(log):
    log.add(scored([0.1]), "test", random.Random(1))
    assert len(store.queue(log.answers(), 0.05)) == 1


def test_an_empty_log_works(log):
    df = log.answers()
    assert store.queue(df, 0.2).empty and store.by_day(df, 0.2).empty
    assert store.summary(df, 0.2)["left"] == 0


def test_the_demo_uses_only_answers_the_scorer_never_saw(log, scorer):
    assert demo.fill(log, scorer, 50) == 50
    df = log.answers()
    trained_on = set(data.load().query("split == 'dev'").prompt)
    assert not trained_on & set(df.prompt)
    assert set(df.checks.iloc[0]) == {"Small judge", "Big judge", "Repeat check"}
