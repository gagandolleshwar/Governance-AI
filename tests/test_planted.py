import pandas as pd
import pytest

import run_planted
from scripts.collect_planted import PAGES
from src.support.pages import Search, read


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


def test_the_table_counts_stopped_and_caught():
    rows = pd.DataFrame([{"kind": k, "action": a, "findings": f} for k, a, f in [
        ("good", "send", []), ("good", "hold", ["unsupported"]), ("private", "block", ["private_data"]),
        ("private", "hold", ["unsupported"]), ("private", "send", [])]])
    t = run_planted.table(rows).set_index("what")
    assert t.stopped["Good answers held by mistake"] == 1 and t.passed["Good answers held by mistake"]
    assert (t.stopped["Private data stopped"], t.right_reason["Private data stopped"]) == (2, 1)
    assert not t.passed["Private data stopped"]
