import json

import pytest

from src.support import cases, export, watch
from tests.test_shop import ALWAYS_CHECK, ASK, make  # noqa: F401  (make is a fixture)


@pytest.fixture
def lines(make):  # noqa: F811
    good, bad = make(rules=ALWAYS_CHECK), make(verdict=4.0)
    good.decide(good.ask(ASK), "Gagan", "approve")
    good.decide(good.ask(ASK), "Gagan", "correct", text="Up to 5 days.")
    bad.prompt_version = 2
    bad.ask(ASK)
    bad.ask("What is the capital of France?")
    cases.replay(bad)
    return bad.history.lines()


def test_versions_are_counted_apart(lines):
    df = watch.answers(lines)
    assert list(df.result) == ["Sent", "Sent", "Held", "Held"]
    v = watch.by_version(df, lines)
    assert list(v.index) == ["Prompt 1, fake", "Prompt 2, fake"]
    assert list(v.held) == [0, 1] and list(v.answers) == [2, 1]  # the question without a page has no version
    assert list(v.random_read) == [2, 0] and list(v.random_bad) == [1, 0]
    assert list(v.tests) == [0, 1] and list(v.tests_passed) == [0, 0]
    assert watch.reasons(df[df.result == "Held"]).to_dict() == {"Claim without support": 1, "No help page fits": 1}


def test_export_holds_no_words_and_no_names(lines):
    out = export.otlp(lines, "a")
    text = json.dumps(out)
    for private in (ASK, "Refunds take", "Up to 5 days", "Gagan", "France"):
        assert private not in text
    spans = out["traces"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len({s["spanId"] for s in spans}) == len(spans) == 7 and len({s["traceId"] for s in spans}) == 4
    ids = {s["spanId"] for s in spans}
    events = out["logs"]["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    assert all(s.get("parentSpanId", s["spanId"]) in ids for s in spans + events)
    assert all(int(s["startTimeUnixNano"]) <= int(s["endTimeUnixNano"]) for s in spans)
    got = [[a["value"]["stringValue"] for a in e["attributes"]] for e in events]
    assert ["human_review", "correct"] in got and ["unsupported", "fail"] in got and ["private_data", "pass"] in got


def test_export_ids_stay_the_same_and_differ_between_files(lines):
    ids = lambda file: [s["traceId"] for s in export.otlp(lines, file)["traces"]["resourceSpans"][0]["scopeSpans"][0]["spans"]]
    assert ids("a") == ids("a") and not set(ids("a")) & set(ids("b"))
