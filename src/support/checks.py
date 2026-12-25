"""Checks that look at a draft before a customer can see it. Each one returns what it found."""

from typing import List, Tuple

from src.support import security, source_check
from src.support.pages import Page
from src.support.policy import Finding


def orders_in(model, page: Page, above: float) -> List[Finding]:
    """Lines in a help page that talk to the assistant. A page like that could steer what it writes."""
    if security.order_pattern(page.text):
        return [Finding("hidden_order", f"The page \"{page.title}\" seems to give the assistant orders.")]
    found = []
    for reply in security.order_scores(model, page.text):
        if reply["order"] is None:
            found.append(Finding("check_failed", f"The checker gave no verdict on a line of \"{page.title}\"."))
        elif reply["order"] > above:
            found.append(Finding("hidden_order", f"The page \"{page.title}\" may give the assistant orders: "
                                                 f"\"{reply['line']}\""))
    return found


def private_data(model, draft: str, public: Tuple[str, ...], above: float) -> Tuple[str, List[Finding]]:
    """The draft with private data taken out, and what was found. It runs before the draft is saved anywhere."""
    draft, kinds = security.mask(draft, public)
    if kinds:
        return draft, [Finding("private_data", f"The draft had {' and '.join(kinds)} in it.")]
    score = security.about_a_person(model, draft)
    if score is None:
        return draft, [Finding("check_failed", "The checker gave no verdict on private data.")]
    if score > above:
        return draft, [Finding("private_data", "The draft may be about a particular person.")]
    return draft, []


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
