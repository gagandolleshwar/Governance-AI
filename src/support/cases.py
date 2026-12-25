"""Every correction a person made becomes a test: would the assistant get it right today?"""

from typing import Dict, List

from src.support.desk import Desk
from src.support.source_check import wrong_margin

SAME = (
    "Question: {question}\n\nCorrect answer, written by a person: {right}\n\nNew answer: {new}\n\n"
    "Does the new answer tell the customer the same thing as the correct answer? First say in a few words what is "
    "the same and what is different. Different wording is fine. End with \"Verdict: correct\" if it means the same, "
    "or \"Verdict: wrong\" if the customer would be told something else."
)


def cases(desk: Desk) -> List[Dict]:
    """The corrected questions, oldest first."""
    return [{"ticket": t["ticket"], "question": t["question"], "right": t["corrected"]}
            for t in desk.tickets() if t["decision"] == "correct"]


def replay(desk: Desk) -> List[Dict]:
    """Asks every corrected question again. A model compares the answers, so this is its opinion.

    Nothing is sent to a customer. Each result is added to the question's history.
    """
    results = []
    for case in cases(desk):
        try:
            draft, _ = desk.write_draft(case["question"])
            new = draft["text"]
            verdict = None
            if new:
                verdict = wrong_margin(desk.checker.explain(SAME.format(**case, new=new))["tokens"])
            result = {"new": new, "passed": verdict is not None and verdict <= 0}
        except Exception as error:
            result = {"new": "", "passed": False, "error": type(error).__name__}
        result = {**result, "prompt_version": desk.prompt_version, "model": desk.writer.name}
        desk.history.add(case["ticket"], "replayed", "tests", result)
        results.append({**case, **result})
    return results
