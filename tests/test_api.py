import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("REVIEW_DB", str(tmp_path_factory.mktemp("db") / "review.db"))
        from api.app import app
        with TestClient(app, base_url="http://localhost") as client:
            yield client


ANSWER = {"prompt": "Who won the match?", "response": "I'm sorry, as an AI I don't have that data."}


def test_scoring_saves_nothing(client):
    reply = client.post("/score", json=ANSWER)
    assert reply.status_code == 200 and 0 < reply.json()["risk"] < 1 and reply.json()["reasons"]
    assert client.get("/summary").json()["logged"] == 0


def test_an_answer_goes_from_the_log_to_a_decision(client):
    logged = client.post("/answers", json=ANSWER)
    assert logged.status_code == 201
    number = logged.json()["id"]
    waiting = client.get("/queue", params={"share": 0.2}).json()
    assert [a["id"] for a in waiting] == [number] and waiting[0]["response"] == ANSWER["response"]
    assert client.put(f"/answers/{number}/decision", json={"bad": True, "note": "no answer"}).status_code == 204
    assert client.get("/queue", params={"share": 1}).json() == []
    assert client.get("/summary").json()["bad"] == 1


@pytest.mark.parametrize("body", [{}, {"prompt": "Hi", "response": "  "}, {"prompt": "Hi", "response": "a" * 20_001}])
def test_empty_or_huge_answers_are_refused(client, body):
    assert client.post("/score", json=body).status_code == 422


def test_unknown_answers_and_bad_shares_are_refused(client):
    assert client.put("/answers/999/decision", json={"bad": True}).status_code == 404
    assert client.put(f"/answers/{2**70}/decision", json={"bad": True}).status_code == 422
    assert client.get("/queue", params={"share": 0}).status_code == 422


def test_half_an_emoji_does_not_break_it(client):
    body = '{"prompt": "Hi", "response": "Hello \\ud83d"}'
    reply = client.post("/answers", content=body, headers={"Content-Type": "application/json"})
    assert reply.status_code == 201
    assert "Hello ?" in [a["response"] for a in client.get("/queue", params={"share": 1}).json()]


def test_other_host_names_are_refused(client):
    assert client.get("/queue", headers={"Host": "evil.example"}).status_code == 400
