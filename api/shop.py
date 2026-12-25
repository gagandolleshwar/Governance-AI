"""The shop workflow over HTTP. /ask and /questions/{id} are for the customer's side, the rest is for reviewers."""

from typing import Annotated, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, BeforeValidator, StringConstraints

from src.support.desk import LONGEST_QUESTION, customer_view
from src.support.history import AlreadyDone

# JSON can carry half of an emoji, which cannot be saved. It becomes a question mark.
Clean = BeforeValidator(lambda text: text.encode("utf-8", "replace").decode() if isinstance(text, str) else text)
Number = Annotated[int, Path(ge=1, lt=2**63)]


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=LONGEST_QUESTION), Clean]


class Seen(BaseModel):
    """What a customer may see. A draft that waits for a person is never in it."""
    id: int
    status: Literal["answered", "waiting", "working"]
    text: str
    note: str


class Waiting(BaseModel):
    ticket: int
    question: str
    draft: str
    pages: List[str]
    action: str
    severity: str
    reasons: List[str]
    random_check: bool


class Decision(BaseModel):
    reviewer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100), Clean]
    decision: Literal["approve", "correct", "reject"]
    text: Annotated[str, StringConstraints(max_length=5_000), Clean] = ""
    severity: Optional[Literal["none", "low", "medium", "high"]] = None
    cause: Annotated[str, StringConstraints(max_length=200), Clean] = ""
    note: Annotated[str, StringConstraints(max_length=2_000), Clean] = ""


router = APIRouter(tags=["shop"])


def _seen(request: Request, number: int) -> Seen:
    return Seen(id=number, **customer_view(_ticket(request, number)))


def _ticket(request: Request, number: int) -> Dict:
    try:
        return request.app.state.desk.ticket(number)
    except KeyError:
        raise HTTPException(404, f"There is no question {number}.") from None


@router.post("/ask", status_code=201)
def ask(body: Question, request: Request) -> Seen:
    """Ask the shop. The reply is the answer, or a line that says a person will look at it."""
    return _seen(request, request.app.state.desk.ask(body.question))


@router.get("/questions/{number}")
def look(number: Number, request: Request) -> Seen:
    """What the customer sees now."""
    return _seen(request, number)


@router.get("/reviews")
def reviews(request: Request) -> List[Waiting]:
    """What waits for a person, the most serious first."""
    return [Waiting(**{k: t[k] for k in Waiting.model_fields}) for t in request.app.state.desk.for_review()]


@router.post("/reviews/{number}", status_code=201)
def decide(number: Number, body: Decision, request: Request) -> Seen:
    """Save a person's decision. A second decision on the same question is refused."""
    _ticket(request, number)
    try:
        request.app.state.desk.decide(number, **body.model_dump())
    except AlreadyDone as problem:
        raise HTTPException(409, str(problem)) from None
    except ValueError as problem:
        raise HTTPException(422, str(problem)) from None
    return _seen(request, number)


@router.get("/history/{number}")
def history(number: Number, request: Request) -> List[Dict]:
    """Every step for one question, oldest first."""
    _ticket(request, number)
    return request.app.state.desk.history.lines(number)
