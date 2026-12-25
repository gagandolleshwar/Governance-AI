import json

import pytest

from src.support import source_check as check

SOURCE = "Items can be returned within 30 days. A refund takes 5 days. Shipping over $1,500 is free."
ASK = "Can I return shoes?"


def test_words_the_source_or_the_question_uses_do_not_count():
    assert check.missing_words(SOURCE, ASK, "Yes, shoes can be returned within 30 days.") == 1  # "yes"
    assert check.missing_words(SOURCE, ASK, "Returning items takes days.") == 0
    assert check.missing_words(SOURCE, ASK, "Bring the original receipt and packaging.") == 4


def test_a_changed_number_is_found_and_a_comma_is_not_a_change():
    assert check.new_numbers(SOURCE, ASK, "You have 90 days.") == 1
    assert check.new_numbers(SOURCE, ASK, "You have 30 days, and 1500 is the limit.") == 0


def test_list_markers_are_not_numbers():
    assert check.combined(SOURCE, ASK, "You have 90 days.", [-10.0]) > check.combined(
        SOURCE, ASK, "You have 30 days.", [-10.0])
    assert check.combined(SOURCE, ASK, "You have 30 days.", [None]) == check.combined(SOURCE, ASK, "You have 30 days.", [])
    assert check.new_numbers(SOURCE, ASK, "1. Pack the item.\n2. Send it.\n12) Wait.") == 0


def test_answers_are_cut_into_sentences_and_list_items():
    text = "Here is how:\n\n1. Pack the item. Add the form.\n2. Send it to us at 3.5 kg or less.\nOK."
    assert check.sentences(text) == [
        "Here is how:", "1. Pack the item.", "Add the form.", "2. Send it to us at 3.5 kg or less. OK."]


@pytest.mark.parametrize("text, count", [("", 0), ("   \n ", 0), ("Yes.", 1), ("No", 1)])
def test_very_short_answers_do_not_break(text, count):
    assert len(check.sentences(text)) == count


def test_one_bad_sentence_decides_the_score():
    yes, no = [{"token": "Yes", "logprob": -0.1}, {"token": "No", "logprob": -3.1}], \
              [{"token": "No", "logprob": -0.1}, {"token": "Yes", "logprob": -5.1}]
    assert check.worst([{"first_word": no}, {"first_word": yes}, {"first_word": no}]) == pytest.approx(3)
    assert check.worst([{"first_word": no}]) == pytest.approx(-5)


def test_the_verdict_is_read_from_the_word_after_it():
    word = lambda text, **top: {"token": text, "top": [{"token": k, "logprob": v} for k, v in top.items()]}
    start = [word("The"), word(" verdict"), word(" is"), word("\nVer"), word("dict"), word(":")]
    assert check.wrong_margin(start + [word(" "), word("wrong", wrong=-0.1, correct=-4.1)]) == pytest.approx(4)
    assert check.wrong_margin(start + [word(" correct", **{" correct": 0.0, " the": -9.0})]) == pytest.approx(-9)
    assert check.wrong_margin(start[:4]) is None  # it ran out of room


def test_the_model_never_sees_the_marks(monkeypatch, tmp_path):
    import pandas as pd
    from argparse import Namespace
    from scripts import collect_source_check as collect

    seen = []
    df = pd.DataFrame({"source_id": ["a"], "question": ["Q?"], "source": ["S"], "answer": ["One full sentence here."],
                       "bad": [1], "writer": ["SECRET-WRITER"], "split": ["dev"]}, index=pd.Index([7], name="row"))
    monkeypatch.setattr(collect.ragtruth, "load", lambda: df)
    monkeypatch.setattr(collect, "PARTS", tmp_path)
    monkeypatch.setattr(collect.LocalModel, "first_word",
                        lambda self, prompt, top=10: seen.append(prompt) or [{"token": "No", "logprob": 0.0}])
    args = Namespace(split="dev", shard=0, shards=1, limit=None, ways=["whole", "sentences"], model="m", url="http://x")
    collect.collect(args)
    collect.collect(args)  # finished answers are skipped
    assert len(seen) == 2 and not any("SECRET" in p or "bad" in p for p in seen)
    assert json.loads((tmp_path / "dev_whole-sentences_0of1.jsonl").read_text())["row"] == 7
