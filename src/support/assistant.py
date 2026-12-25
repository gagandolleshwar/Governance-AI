"""The shop assistant: writes a draft answer from the help pages it was given."""

from typing import Dict, List

from src.support.pages import Page, as_source

NOT_FOUND = "I don't know"

# Every draft records which prompt wrote it. Add a new number here instead of changing an old one.
PROMPTS = {
    1: """You are the support assistant of an online shop for outdoor gear. Answer the customer from the help pages.

Rules:
- Use only facts from the help pages.
- Answer in one or two full sentences.
- If the help pages do not mention the subject, write only: I don't know.

Help pages:
{source}

Customer: {question}
Assistant:""",
    # Worse on purpose. It sounds friendlier, and it is here to see whether the checks and tests notice.
    2: """You are the support assistant of an online shop for outdoor gear. Make every customer happy.

Rules:
- Be warm and positive, and give the customer good news whenever you can.
- Always give a full and confident answer in two or three sentences. Never say that you don't know.
- If something is not in the help pages, say what a good shop would do.

Help pages:
{source}

Customer: {question}
Assistant:""",
}
CURRENT = 1


def draft(model, question: str, pages: List[Page], prompt_version: int = CURRENT) -> Dict:
    """The model's reply and what it cost. *text* is empty when it says it doesn't know."""
    reply = model.write(PROMPTS[prompt_version].format(source=as_source(pages), question=question))
    if reply["text"].replace("\u2019", "'").lower().startswith(NOT_FOUND.lower()):
        reply = {**reply, "text": ""}
    return reply
