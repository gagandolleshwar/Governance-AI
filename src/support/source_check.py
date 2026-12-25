"""Is an answer supported by the pages it was written from?

Four ways to ask, from cheap to slow. A higher score means less support:

- missing_words and new_numbers only compare words, and ask no model.
- ask_whole asks a local model about the whole answer.
- ask_sentences asks it about each sentence, so one bad line can't hide in a long answer.
- ask_explained does the same, but the model must copy the closest part of the source before it judges.

The shop uses combined, one score from missing_words, new_numbers and ask_explained.
"""

import re
from typing import Dict, List, Optional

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

EXPLAINED = (
    "Source:\n{source}\n\nQuestion: {question}\nSentence from the reply: {sentence}\n\n"
    "Is this sentence true to the source? First copy the closest part of the source. Then say in a few words what "
    "is the same and what is different. End with \"Verdict: correct\" or \"Verdict: wrong\". Leaving something out "
    "is not wrong. Changing a number, a condition or a yes to a no is wrong, and so is adding a new fact."
)


def words(text: str) -> List[str]:
    """Words that carry meaning, in lower case, with a plural or verb ending cut off."""
    found = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in found if w not in ENGLISH_STOP_WORDS]


def numbers(text: str) -> List[str]:
    """Numbers as written, without commas: "1,500" and "1500" are the same. List markers don't count."""
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    return [n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def missing(find, source: str, question: str, answer: str) -> List[str]:
    """What *find* (words or numbers) gets from the answer, but not from the source or the question."""
    known = set(find(source)) | set(find(question))
    return [x for x in dict.fromkeys(find(answer)) if x not in known]


def missing_words(source: str, question: str, answer: str) -> int:
    """How many different words the answer uses that are in neither the source nor the question."""
    return len(missing(words, source, question, answer))


def new_numbers(source: str, question: str, answer: str) -> int:
    """How many different numbers the answer gives that are in neither the source nor the question."""
    return len(missing(numbers, source, question, answer))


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


# Fitted by run_combined.py on the 1,500 RAGTruth answers that had already been scored.
WEIGHTS = {"missing_words": 0.0908, "new_numbers": 1.1694, "worst": 0.0400, "flagged": 0.1209}
START = -3.5227


def combined(source: str, question: str, answer: str, wrong: List[Optional[float]]) -> float:
    """One score from the word count, the number check and the AI check. Higher means less support.

    *wrong* has the AI check's score for each sentence. A sentence without a verdict counts as neither: 0.
    """
    wrong = [w or 0.0 for w in wrong] or [0.0]
    parts = {"missing_words": missing_words(source, question, answer),
             "new_numbers": new_numbers(source, question, answer),
             "worst": max(wrong), "flagged": sum(w > 0 for w in wrong)}
    return START + sum(WEIGHTS[name] * value for name, value in parts.items())


def ask_whole(model: LocalModel, source: str, question: str, answer: str) -> List[Dict]:
    return model.first_word(WHOLE.format(source=source, question=question, answer=answer))


def ask_sentences(model: LocalModel, source: str, question: str, answer: str) -> List[Dict]:
    """One reply for each sentence, with the sentence beside it."""
    return [{"sentence": s, "first_word": model.first_word(
        SENTENCE.format(source=source, question=question, sentence=s))} for s in sentences(answer)]


def ask_explained(model: LocalModel, source: str, question: str, answer: str) -> List[Dict]:
    """For each sentence: the model's words, and how far it leans to "wrong" (above 0) or "correct" (below 0)."""
    out = []
    for sentence in sentences(answer):
        reply = model.explain(EXPLAINED.format(source=source, question=question, sentence=sentence))
        out.append({"sentence": sentence, "text": reply["text"], "wrong": wrong_margin(reply["tokens"])})
    return out


def wrong_margin(tokens: List[Dict]) -> Optional[float]:
    return margin(tokens, "wrong", "correct")


def margin(tokens: List[Dict], bad: str, good: str) -> Optional[float]:
    """The log ratio of *bad* to *good* right after "Verdict:". None when the model never got to one."""
    text = ""
    for i, token in enumerate(tokens):
        text += token["token"]
        if not re.search(r"verdict:\W*$", text.lower()):
            continue
        for nearby in tokens[i + 1 : i + 4]:  # a space or a star can come first
            chance = {}
            for w in nearby["top"]:
                chance.setdefault(w["token"].strip(" *\"'.").lower(), w["logprob"])
            if bad in chance or good in chance:
                least = min(chance.values())  # a missing word is at most this likely
                return round(chance.get(bad, least) - chance.get(good, least), 4)
    return None


def worst(replies: List[Dict]) -> float:
    """The score of the least supported sentence."""
    return max((yes_margin(r["first_word"]) for r in replies), default=0.0)
