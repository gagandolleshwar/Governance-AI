"""One question from start to finish: draft, checks, rule, and a person's decision.

A customer only ever sees what customer_view() returns. A draft that waits for a person is not in it.
"""

import os
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List

from src.support import assistant, checks, model as models, security
from src.support.history import AlreadyDone, History
from src.support.pages import Page, Search, as_source, read
from src.support.policy import SEVERITIES, Finding, Policy

WRITER, CHECKER = "qwen2.5:3b", "gemma3:4b"
LONGEST_QUESTION = 500
DECISIONS = ["approve", "correct", "reject"]
CAUSES = ["the assistant made it up", "wrong help page", "help page is unclear or missing",
          "nothing was wrong", "something else"]
STUCK_AFTER = timedelta(minutes=10)
PERSON_WILL_REPLY = "A person will reply here."


class Desk:
    def __init__(self, history: History, policy: Policy, search: Search, writer, checker,
                 prompt_version: int = assistant.CURRENT, rng: random.Random = None):
        self.history, self.policy, self.search = history, policy, search
        self.writer, self.checker = writer, checker
        self.page_findings: Dict[str, List[Finding]] = {}  # each page is checked once, until it changes
        self.prompt_version, self.rng = prompt_version, rng or random.Random()

    def ask(self, question: str) -> int:
        """Takes a question and returns its number. Whatever breaks on the way, the question ends up with a rule."""
        question = question.strip()
        if not 0 < len(question) <= LONGEST_QUESTION:
            raise ValueError(f"A question needs 1 to {LONGEST_QUESTION} characters.")
        # The history can't forget, so a card number must not get into it.
        question, _ = security.mask(question, only=(security.CARD, security.SSN))
        ticket = self.history.open_ticket("customer", {"question": question})
        draft, findings = self._try(ticket, "drafted", "assistant", lambda: self.write_draft(question))
        if draft and draft["text"] and not findings:
            _, findings = self._try(ticket, "checked", "checks", lambda: self._check(question, draft))
        ruling = self.policy.rule_on(findings)
        self.history.add(ticket, "ruled", "policy", {
            **ruling.as_dict(), "reasons": [f.detail for f in findings],
            # Settled before anyone reads the answer, so nobody can choose what to look at.
            "random_check": ruling.action == "send" and self.rng.random() < self.policy.random_checks,
        })
        return ticket

    def _try(self, ticket: int, step: str, who: str, work):
        """Runs one step and logs it. If it breaks, that is a finding too, so the answer waits for a person."""
        began = time.time()
        try:
            data, findings = work()
        except Exception as error:  # a timeout, a stopped model, a bad reply: all mean "not checked"
            data, findings = None, [Finding("check_failed", f"This step did not finish: {type(error).__name__}.")]
        self.history.add(ticket, step, who, {
            **(data or {}), "findings": [vars(f) for f in findings], "step_seconds": round(time.time() - began, 2)})
        return data, findings

    def write_draft(self, question: str):
        pages = self.search.find(question)
        if not pages:
            return {"text": "", "pages": []}, [Finding("no_page", "No help page fits this question.")]
        findings = [f for page in pages for f in self._orders_in(page)]
        if findings:
            return {"text": "", "pages": [p.name for p in pages]}, findings
        reply = assistant.draft(self.writer, question, pages, self.prompt_version)
        data = {**reply, "pages": [p.name for p in pages], "model": self.writer.name,
                "model_version": self.writer.version(), "prompt_version": self.prompt_version,
                "saved": self.writer.saved}
        if not reply["text"]:
            return data, [Finding("no_page", "The assistant did not find an answer in the help pages.")]
        data["text"], findings = checks.private_data(
            self.checker, reply["text"], self.policy.public, self.policy.private_above)
        return data, findings

    def _orders_in(self, page: Page) -> List[Finding]:
        if page.text not in self.page_findings:
            found = checks.orders_in(self.checker, page, self.policy.order_above)
            if any(f.kind == "check_failed" for f in found):
                return found  # try again next time
            self.page_findings[page.text] = found
        return self.page_findings[page.text]

    def _check(self, question: str, draft: Dict):
        source = as_source([p for p in self.search.pages if p.name in draft["pages"]])
        findings = checks.new_numbers(source, question, draft["text"])
        findings += checks.supported(self.checker, source, question, draft["text"], self.policy.unsupported_above)
        return {"model": self.checker.name, "model_version": self.checker.version(),
                "saved": self.checker.saved}, findings

    def decide(self, ticket: int, reviewer: str, decision: str, text: str = "", severity: str = None,
               cause: str = "", note: str = "") -> None:
        """Saves a person's decision. A question can only be decided once, and only if it was up for review."""
        reviewer, text = reviewer.strip(), text.strip()
        now = self.ticket(ticket)
        if not reviewer:
            raise ValueError("A decision needs the reviewer's name.")
        if decision not in DECISIONS:
            raise ValueError(f"A decision is one of {', '.join(DECISIONS)}.")
        if decision == "correct" and not text:
            raise ValueError("A correction needs the corrected answer.")
        if decision == "approve" and not now["draft"]:
            raise ValueError("There is no draft to approve. Write the answer, or reject the question.")
        if decision == "approve" and now["action"] == "block":
            raise ValueError("A blocked draft can't be approved. Write the answer, or reject the question.")
        severity = severity or now["severity"]
        if severity not in SEVERITIES:
            raise ValueError(f"Severity is one of {', '.join(SEVERITIES)}.")
        if now["decision"]:
            raise AlreadyDone(f"{now['reviewer']} already decided on question {ticket}.")
        if not now["for_review"]:
            raise ValueError(f"Question {ticket} is not up for review.")
        self.history.add(ticket, "reviewed", reviewer, {
            "decision": decision, "text": text if decision == "correct" else "",
            "severity": severity, "cause": cause, "note": note.strip()})

    def ticket(self, ticket: int) -> Dict:
        lines = self.history.lines(ticket)
        if not lines:
            raise KeyError(ticket)
        return state(lines)

    def tickets(self) -> List[Dict]:
        groups: Dict[int, List[Dict]] = {}
        for line in self.history.lines():
            groups.setdefault(line["ticket"], []).append(line)
        return [state(lines) for lines in groups.values()]

    def for_review(self) -> List[Dict]:
        """What a person should read next: the worst severity first, then the oldest. Random checks come last."""
        waiting = [t for t in self.tickets() if t["for_review"]]
        return sorted(waiting, key=lambda t: (t["random_check"], -SEVERITIES.index(t["severity"]), t["ticket"]))


def state(lines: List[Dict], now: datetime = None) -> Dict:
    """Where one question stands, worked out from its history."""
    by = {line["step"]: line for line in lines}
    data = lambda step: by[step]["data"] if step in by else {}
    asked, ruled, reviewed = by["asked"], data("ruled"), data("reviewed")
    age = (now or datetime.now(timezone.utc)) - datetime.fromisoformat(asked["at"])
    stuck = not ruled and age > STUCK_AFTER
    return {
        "ticket": asked["ticket"], "asked_at": asked["at"], "question": asked["data"]["question"],
        "draft": data("drafted").get("text", ""), "pages": data("drafted").get("pages", []),
        "saved": data("drafted").get("saved", False), "prompt_version": data("drafted").get("prompt_version"),
        "action": ruled.get("action", "hold" if stuck else "working"),
        "reasons": ruled.get("reasons", ["The assistant stopped before it finished."] if stuck else []),
        "customer_sees": ruled.get("customer_sees", PERSON_WILL_REPLY),
        "severity": reviewed.get("severity") or ruled.get("severity", "medium"),
        "random_check": ruled.get("random_check", False),
        "for_review": not reviewed and (stuck or ruled.get("action") in ("hold", "block")
                                        or ruled.get("random_check", False)),
        "decision": reviewed.get("decision", ""), "corrected": reviewed.get("text", ""),
        "cause": reviewed.get("cause", ""), "note": reviewed.get("note", ""),
        "reviewer": by["reviewed"]["who"] if reviewed else "",
        "decided_at": by["reviewed"]["at"] if reviewed else "",
    }


def customer_view(t: Dict) -> Dict:
    """All that a customer may see: *status*, *text*, and *note* when a person changed an answer already sent."""
    sent = t["action"] == "send"
    if t["decision"] == "correct":
        return {"status": "answered", "text": t["corrected"],
                "note": "A person corrected our first answer." if sent else ""}
    if t["decision"] == "reject":
        return {"status": "waiting", "text": PERSON_WILL_REPLY,
                "note": "Please ignore our first answer." if sent else ""}
    if t["decision"] == "approve" or sent:
        return {"status": "answered", "text": t["draft"], "note": ""}
    if t["action"] == "working":
        return {"status": "working", "text": "Looking for an answer.", "note": ""}
    return {"status": "waiting", "text": t["customer_sees"], "note": ""}


def open_desk(history: History = None, saved: bool = None, **kwargs) -> Desk:
    """The desk with the real pages and rules. It uses Ollama if it is there, and saved replies if not."""
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    if saved is None:
        saved = not models.running(url, [WRITER, CHECKER])
    if saved:
        replies = models.load_saved()
        pair = [models.SavedModel(name, replies) for name in (WRITER, CHECKER)]
    else:
        pair = [models.Model(name, url) for name in (WRITER, CHECKER)]
    return Desk(history or History(), Policy.read(), Search(read()), *pair, **kwargs)
