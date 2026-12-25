import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("REVIEW_DB", str(tmp_path_factory.mktemp("db") / "review.db"))
        patch.setenv("SHOP_DB", str(tmp_path_factory.mktemp("shop") / "shop.db"))
        patch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing runs there, so it uses the saved replies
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


def test_a_held_draft_stays_away_from_the_customer_until_a_person_decides(client):
    seen = client.post("/ask", json={"question": "Can I use two discount codes?"}).json()
    assert seen["status"] == "waiting"
    waiting = client.get("/reviews").json()[0]
    assert waiting["ticket"] == seen["id"] and waiting["draft"]
    look = lambda: client.get(f"/questions/{seen['id']}")
    assert waiting["draft"] not in look().text

    body = {"reviewer": "Gagan", "decision": "correct", "text": "No, discount codes cannot be combined."}
    assert client.post(f"/reviews/{seen['id']}", json={**body, "text": " "}).status_code == 422
    assert client.post(f"/reviews/{seen['id']}", json=body).json()["text"] == body["text"]
    assert client.post(f"/reviews/{seen['id']}", json={**body, "reviewer": "Sam"}).status_code == 409
    assert look().json() == {"id": seen["id"], "status": "answered", "text": body["text"], "note": ""}
    assert [x["step"] for x in client.get(f"/history/{seen['id']}").json()] == [
        "asked", "drafted", "checked", "ruled", "reviewed"]


@pytest.mark.parametrize("question", ["", "   ", "a" * 501])
def test_empty_or_huge_questions_are_refused(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_unknown_questions_are_not_found(client):
    assert client.get("/questions/999").status_code == 404
    assert client.get("/history/999").status_code == 404
    assert client.post("/reviews/999", json={"reviewer": "G", "decision": "reject"}).status_code == 404


def test_other_host_names_are_refused(client):
    assert client.get("/queue", headers={"Host": "evil.example"}).status_code == 400
