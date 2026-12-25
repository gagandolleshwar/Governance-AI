"""The shop's help pages, and a simple word search over them."""

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.support.source_check import words

FOLDER = Path("data/shop/pages")


def _terms(text: str) -> List[str]:
    """Words for the search. Without the last "e", so that "store" and "stores" are the same word."""
    return [w.rstrip("e") for w in words(text)]


@dataclass(frozen=True)
class Page:
    name: str
    title: str
    text: str


def read(folder: Path = FOLDER) -> List[Page]:
    pages = []
    for path in sorted(Path(folder).glob("*.md")):
        title, _, text = path.read_text(encoding="utf-8").partition("\n")
        pages.append(Page(path.stem, title.lstrip("# ").strip(), text.strip()))
    return pages


class Search:
    """Finds the pages that share the most telling words with a question."""

    def __init__(self, pages: List[Page], least: float = 0.1):
        self.pages, self.least = pages, least
        # The title says what a page is about, so its words count twice.
        self.index = TfidfVectorizer(analyzer=_terms, sublinear_tf=True)
        self.table = self.index.fit_transform([f"{p.title} {p.title} {p.text}" for p in pages])

    def find(self, question: str, most: int = 3) -> List[Page]:
        """The best pages, best first. Empty when no page shares enough with the question."""
        match = (self.table @ self.index.transform([question]).T).toarray().ravel()
        return [self.pages[i] for i in np.argsort(-match, kind="stable")[:most] if match[i] >= self.least]


def as_source(pages: List[Page]) -> str:
    return "\n\n".join(f"{p.title}\n{p.text}" for p in pages)
