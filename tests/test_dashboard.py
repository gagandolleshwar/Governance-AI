from streamlit.testing.v1 import AppTest

from src.review import store
from tests.conftest import ROOT


def test_dashboard_runs_and_the_slider_changes_the_flags():
    app = AppTest.from_file(str(ROOT / "dashboard/study.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "713 of 1200"
    app.slider[0].set_value(0.8).run()
    assert not app.exception
    assert app.metric[0].value == "226 of 1200"


def test_empty_filter_shows_a_message():
    app = AppTest.from_file(str(ROOT / "dashboard/study.py"), default_timeout=60).run()
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert "No answers match" in app.info[0].value


def test_review_queue_from_loading_to_undo(tmp_path, monkeypatch):
    monkeypatch.setenv("REVIEW_DB", str(tmp_path / "review.db"))
    app = AppTest.from_file(str(ROOT / "dashboard/review_queue.py"), default_timeout=120).run()
    assert "no answers yet" in app.info[0].value
    app.button[0].click().run()
    assert not app.exception
    start = int(app.metric[0].value)
    assert start > 40  # the top 20% of 200, plus random checks

    button = lambda label: next(b for b in app.button if b.label == label)
    button("Mark as bad").click().run()
    assert not app.exception
    assert [app.metric[i].value for i in range(3)] == [str(start - 1), "1", "1"]
    assert "Saved answer" in app.success[0].value
    second = app.text[0].value
    button("Skip for now").click().run()
    assert app.text[0].value != second and app.metric[1].value == "1"
    button("Undo").click().run()
    assert [app.metric[i].value for i in range(3)] == [str(start), "0", "0"]


def test_review_queue_with_your_own_answers(tmp_path, monkeypatch):
    """Answers from the API have no label and no AI checks to show."""
    monkeypatch.setenv("REVIEW_DB", str(tmp_path / "review.db"))
    store.Store().add([{"prompt": "q", "response": "a", "risk": 0.5, "reasons": ["why"]}], "api")
    app = AppTest.from_file(str(ROOT / "dashboard/review_queue.py"), default_timeout=60).run()
    app.text_input[0].set_value("made up")
    next(b for b in app.button if b.label == "Mark as bad").click().run()
    assert not app.exception
    assert "Saved answer" in app.success[0].value and "labeled" not in app.success[0].value
    assert "Load 200 real ChatGPT answers" in [b.label for b in app.button]  # nothing left, so it offers more
    next(b for b in app.button if b.label == "Undo").click().run()
    assert app.text_input[0].value == "made up"


def test_shop_pages_from_question_to_history(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOP_DB", str(tmp_path / "shop.db"))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing runs there, so it uses the saved replies
    page = lambda name: AppTest.from_file(str(ROOT / f"dashboard/shop_{name}.py"), default_timeout=60).run()
    button = lambda app, label: next(b for b in app.button if b.label == label)
    for name in ("ask", "review", "history", "watch"):
        assert not page(name).exception  # nothing has been asked yet

    ask = page("ask")
    button(ask, "Ask").click().run()
    assert not ask.exception
    assert "A person is checking this answer." in ask.chat_message[1].text[0].value

    review = page("review")
    draft = review.text[1].value
    assert draft not in str(ask.chat_message[1].text)
    review.text_area[0].set_value("No, they can't be combined.")
    button(review, "Send the correction").click().run()
    assert "needs the reviewer's name" in review.error[0].value
    review.text_input(key="reviewer").set_value("Gagan")
    button(review, "Send the correction").click().run()
    assert not review.exception and "saved" in review.success[0].value

    button(ask, "Check for a reply").click().run()
    assert "No, they can't be combined." in ask.chat_message[1].text[0].value
    history = page("history")
    assert not history.exception and "Gagan" in str([c.value for c in history.caption])
    seen = page("watch")
    assert not seen.exception and [m.value for m in seen.metric[:3]] == ["1", "100%", "no data"]


def test_every_example_question_has_saved_replies(tmp_path, monkeypatch):
    from src.support import desk, history
    shop = desk.open_desk(history.History(tmp_path / "shop.db"), saved=True)
    for question in open(ROOT / "data/shop/example_questions.txt", encoding="utf-8").read().splitlines():
        assert "NoSavedReply" not in str(shop.ticket(shop.ask(question))["reasons"]), question
