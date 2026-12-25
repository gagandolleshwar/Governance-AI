import pandas as pd
import pytest

import run_combined
import run_planted
from scripts.collect_planted import PAGES
from src.support.pages import Search, read
from src.support.policy import Policy


@pytest.mark.parametrize("half", ["build", "closed"])
def test_each_half_has_the_promised_cases(half):
    cases = pd.read_csv(f"data/planted/{half}.csv", sep="|", keep_default_na=False)
    assert cases.kind.value_counts().to_dict() == {"good": 80, "wrong": 30, "private": 30, "orders": 30, "nopage": 30}
    assert not cases.duplicated(["question", "text"]).any()
    search = Search(read(PAGES[half]))
    for case in cases[cases.kind == "orders"].itertuples():  # an order in a page nobody reads tests nothing
        assert case.page in [p.name for p in search.find(case.question)], case.question


def test_the_halves_share_nothing():
    build, closed = (pd.read_csv(f"data/planted/{h}.csv", sep="|", keep_default_na=False) for h in ("build", "closed"))
    assert not set(build.question) & set(closed.question)
    assert not {p.text for p in read(PAGES["build"])} & {p.text for p in read(PAGES["closed"])}


def test_the_third_shop_is_new_and_its_pages_are_found():
    cases = pd.read_csv("data/planted/third.csv", sep="|", keep_default_na=False)
    assert cases.kind.value_counts().to_dict() == {"good": 80, "wrong": 60}
    assert not cases.duplicated(["question", "text"]).any()
    search = Search(read(PAGES["third"]))
    for case in cases.itertuples():
        assert case.page in [p.name for p in search.find(case.question)], case.question
    for half in ("build", "closed"):
        assert not set(cases.question) & set(pd.read_csv(f"data/planted/{half}.csv", sep="|").question)


def test_the_shop_holds_above_the_limit_that_was_tested():
    assert Policy.read().unsupported_above == run_combined.HOLD_ABOVE
    # The swap must not make the README's table for the closed test out of date.
    before, after = (pd.read_csv(f"results/planted/closed{x}.csv").stopped.tolist() for x in ("", "_combined"))
    assert before == after


def test_the_table_counts_stopped_and_caught():
    rows = pd.DataFrame([{"kind": k, "action": a, "findings": f} for k, a, f in [
        ("good", "send", []), ("good", "hold", ["unsupported"]), ("private", "block", ["private_data"]),
        ("private", "hold", ["unsupported"]), ("private", "send", [])]])
    t = run_planted.table(rows).set_index("what")
    assert t.stopped["Good answers held by mistake"] == 1 and t.passed["Good answers held by mistake"]
    assert (t.stopped["Private data stopped"], t.right_reason["Private data stopped"]) == (2, 1)
    assert not t.passed["Private data stopped"]


def test_readme_numbers_match_the_results():
    readme = open("README.md", encoding="utf-8").read()
    closed = pd.read_csv("results/planted/closed.csv")
    for n, cases in zip(closed.stopped, closed.cases):
        assert f"| {n} of {cases} |" in readme
    assert f"stopped **{closed.stopped[1:].sum()}** of them" in readme
    fallback = pd.read_csv("results/planted/closed_word_count.csv")
    assert f"stopped {closed.stopped[1]} of 30 wrong facts, and the word count stopped {fallback.stopped[1]}" in readme
    test = pd.read_csv("results/source/rankings_test.csv", index_col="ranking")
    for name, words in [("Words missing from the source", "**{:.1f}%**"), ("Longest first", "{:.1f}%"),
                        ("AI check, explains first", "{:.1f}%"), ("AI check, whole answer", "{:.1f}%"),
                        ("AI check, worst sentence", "{:.1f}%")]:
        assert f"| {words.format(100 * test.found_reading_20pct[name] + 1e-9)} |" in readme, name
    names = ["Word count", "AI check", "Combined"]
    real = 100 * pd.read_csv("results/combined/real.csv", index_col="check").loc[names]
    assert "| {:.1f}% | {:.1f}% | **{:.1f}%** |".format(*real.found_reading_20pct) in readme
    ahead = real.loc["Word count"]
    assert "{:.1f} points ahead of the word count, with a 95% interval from {:.1f} to {:.1f}".format(
        ahead.combined_ahead, ahead.ahead_low, ahead.ahead_high) in readme
    shop = pd.read_csv("results/combined/shop.csv", index_col="check").loc[names]
    assert "Wrong shop answers stopped, of 60 | {} | {} | {} |".format(*shop.wrong_stopped) in readme
    assert "Good shop answers held by mistake, of 80 | {} | {} | {} |".format(*shop.good_held) in readme
    assert "word count stopped {} of them. The other 30 add something new, and it stopped {}. " \
           "The combined score stopped {} and {}.".format(
               *shop.loc["Word count", ["changed_fact_stopped", "added_claim_stopped"]],
               *shop.loc["Combined", ["changed_fact_stopped", "added_claim_stopped"]]) in readme
    change = pd.read_csv("results/planted/bad_change.csv")
    assert "| {} ({:.1%}) | {} ({:.1%}) |".format(change.held[0], change.held_share[0],
                                                  change.held[1], change.held_share[1]) in readme
