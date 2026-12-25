"""A small API: send an AI answer, get the chance that it is bad, and keep a queue for people to read.

    uvicorn api.app:app

There is no login, so keep it on your own machine. The interactive docs are at /docs.
"""

from contextlib import asynccontextmanager
from typing import Annotated, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, BeforeValidator, StringConstraints

from api import shop
from src.review import store
from src.review.scorer import Scorer
from src.support.desk import open_desk

# JSON can carry half of an emoji, which cannot be saved. It becomes a question mark.
Clean = BeforeValidator(lambda text: text.encode("utf-8", "replace").decode() if isinstance(text, str) else text)
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000), Clean]


class Answer(BaseModel):
    prompt: Text
    response: Text


class NewAnswer(Answer):
    source: Annotated[str, StringConstraints(max_length=100), Clean] = "api"


class Score(BaseModel):
    risk: float
    reasons: List[str]


class Logged(Score):
    id: int


class Queued(Logged):
    prompt: str
    response: str


class Decision(BaseModel):
    bad: bool
    note: Annotated[str, StringConstraints(max_length=2_000), Clean] = ""


@asynccontextmanager
async def start(app: FastAPI):
    app.state.scorer = Scorer()  # takes a few seconds, so it happens once
    app.state.store = store.Store()
    app.state.desk = open_desk()
    yield


app = FastAPI(title="Answer review", version="2.0", lifespan=start)
app.include_router(shop.router)
# Without this, a web page could point its own address at this machine and read the log through the browser.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/score")
def score(answer: Answer, request: Request) -> Score:
    """The estimated chance that a person would call this answer bad. Nothing is saved."""
    return Score(**request.app.state.scorer.score([answer.prompt], [answer.response])[0])


@app.post("/answers", status_code=201)
def log_answer(answer: NewAnswer, request: Request) -> Logged:
    """Score an answer and add it to the log, so it can show up in the queue."""
    scored = request.app.state.scorer.score([answer.prompt], [answer.response])[0]
    row = {"prompt": answer.prompt, "response": answer.response, **scored}
    return Logged(id=request.app.state.store.add([row], answer.source)[0], **scored)


@app.get("/queue")
def read_queue(
    request: Request,
    share: Annotated[float, Query(gt=0, le=1, description="Share of all answers a person has time to read")] = 0.2,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> List[Queued]:
    """What to read next, riskiest first, with a few random checks between."""
    left = store.queue(request.app.state.store.answers(), share).head(limit)
    return [Queued(**row) for row in left[["id", "risk", "reasons", "prompt", "response"]].to_dict("records")]


@app.put("/answers/{answer_id}/decision", status_code=204)
def decide(answer_id: Annotated[int, Path(ge=1, lt=2**63)], decision: Decision, request: Request) -> None:
    """Save what a person decided. Sending it again replaces the first decision."""
    try:
        request.app.state.store.decide(answer_id, decision.bad, decision.note)
    except KeyError:
        raise HTTPException(404, f"There is no answer {answer_id}.")


@app.get("/summary")
def read_summary(
    request: Request, share: Annotated[float, Query(gt=0, le=1)] = 0.2,
) -> Dict[str, Optional[int]]:
    return store.summary(request.app.state.store.answers(), share)
