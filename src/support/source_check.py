"""Is an answer supported by the pages it was written from?

Three ways to ask, from cheap to slow. A higher score means less support:

- missing_words and new_numbers only compare words, and ask no model.
- ask_whole asks a local model about the whole answer.
- ask_sentences asks it about each sentence, so one bad line can't hide in a long answer.
"""

import re
from typing import Dict, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.triage.local_model import LocalModel, yes_margin

# The pages come first, so the model reads them once and reuses that for every sentence.
WHOLE = (
    "You check a support assistant's answers against its source.\n\n"
    "Source:\n{source}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}\n\n"
    "Does the answer contain any detail that the source does not state, or that goes against the source? "
    "Reply with one word, Yes or No."
)
SENTENCE = (
    "You check a support assistant's answers against its source.\n\n"
    "Source:\n{source}\n\nQuestion:\n{question}\n\nOne sentence from the answer:\n{sentence}\n\n"
    "Does this sentence contain any detail that the source does not state, or that goes against the source? "
    "Reply with one word, Yes or No."
)


def words(text: str) -> List[str]:
    """Words that carry meaning, in lower case, with a plural or verb ending cut off."""
    found = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in found if w not in ENGLISH_STOP_WORDS]


def numbers(text: str) -> List[str]:
    """Numbers as written, without commas: "1,500" and "1500" are the same. List markers don't count."""
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    return [n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def missing_words(source: str, question: str, answer: str) -> int:
    """How many different words the answer uses that are in neither the source nor the question."""
    return len(set(words(answer)) - set(words(source)) - set(words(question)))


def new_numbers(source: str, question: str, answer: str) -> int:
    """How many different numbers the answer gives that are in neither the source nor the question."""
    return len(set(numbers(answer)) - set(numbers(source)) - set(numbers(question)))


def sentences(answer: str) -> List[str]:
    """The answer cut into sentences and list items. Pieces under three words join the next one."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\d*-])|\n+", answer)
    out, short = [], ""
    for part in (p.strip() for p in parts):
        if not part:
            continue
        part = f"{short} {part}".strip()
        if len(re.findall(r"[A-Za-z]{2,}", part)) < 3:
            short = part
        else:
            out.append(part)
            short = ""
    if short:
        out = out[:-1] + [f"{out[-1]} {short}"] if out else [short]
    return out


def ask_whole(model: LocalModel, source: str, question: str, answer: str) -> List[Dict]:
    return model.first_word(WHOLE.format(source=source, question=question, answer=answer))


def ask_sentences(model: LocalModel, source: str, question: str, answer: str) -> List[Dict]:
    """One reply for each sentence, with the sentence beside it."""
    return [{"sentence": s, "first_word": model.first_word(
        SENTENCE.format(source=source, question=question, sentence=s))} for s in sentences(answer)]


def worst(replies: List[Dict]) -> float:
    """The score of the least supported sentence."""
    return max((yes_margin(r["first_word"]) for r in replies), default=0.0)
