"""Checks that look at a draft before a customer can see it. Each one returns what it found."""

from typing import List

from src.support import source_check
from src.support.policy import Finding


def new_numbers(source: str, question: str, draft: str) -> List[Finding]:
    """A price or a number of days that the help pages don't have. This asks no model."""
    known = set(source_check.numbers(source)) | set(source_check.numbers(question))
    new = [n for n in dict.fromkeys(source_check.numbers(draft)) if n not in known]
    return [Finding("unsupported", f"The help pages do not have the number {n}.") for n in new]


def supported(model, source: str, question: str, draft: str, above: float) -> List[Finding]:
    """Asks a second model to compare each sentence with the help pages."""
    found = []
    for reply in source_check.ask_explained(model, source, question, draft):
        if reply["wrong"] is None:
            found.append(Finding("check_failed", f"The checker gave no verdict on: \"{reply['sentence']}\""))
        elif reply["wrong"] > above:
            found.append(Finding("unsupported", f"The help pages may not support: \"{reply['sentence']}\""))
    return found
