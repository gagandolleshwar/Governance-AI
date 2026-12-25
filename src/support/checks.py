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


def supported(model, source: str, question: str, draft: str, above: float) -> Tuple[float, List[Finding]]:
    """One score from the word count, the number check and a second model, and why the draft is held above *above*."""
    replies = source_check.ask_explained(model, source, question, draft)
    score = source_check.combined(source, question, draft, [r["wrong"] for r in replies])
    found = [Finding("check_failed", f"The checker gave no verdict on: \"{r['sentence']}\"")
             for r in replies if r["wrong"] is None]
    if score <= above:
        return score, found
    numbers = source_check.missing(source_check.numbers, source, question, draft)
    details = [f"The help pages do not have the number {n}." for n in numbers]
    details += [f"The help pages may not support: \"{r['sentence']}\"" for r in replies if (r["wrong"] or 0) > 0]
    if not details:
        words = source_check.missing(source_check.words, source, question, draft)
        details = [f"The help pages do not use these words: {', '.join(words)}."]
    return score, found + [Finding("unsupported", d) for d in details]
