"""Real answers to try the queue with. They come from the closed half, which the scorer never saw."""

import random
from typing import Dict, List

from src.triage import data, rank
from src.review.scorer import Scorer
from src.review.store import Store


SOURCE = "HaluEval, closed half"


def answers(scorer: Scorer, n: int = 200) -> List[Dict]:
    """The first *n* in the fixed random order, with the human label and what the saved checks said."""
    df = data.load()
    df = df[df.split == "test"].head(n).set_index("row").join(rank.replies("test"))
    scored = scorer.score(list(df.prompt), list(df.response))
    say = lambda bad: "looks bad" if bad else "looks fine"
    return [{
        "prompt": r.prompt, "response": r.response, "known_bad": int(r.bad), **s,
        "checks": {
            "Small judge": say(r.judge > 0),
            "Big judge": say(r.big_judge > 0),
            "Repeat check": "the repeats disagree with it" if r.repeat > 0 else "the repeats agree with it",
        },
    } for r, s in zip(df.itertuples(), scored)]


def fill(store: Store, scorer: Scorer, n: int = 200) -> int:
    return len(store.add(answers(scorer, n), source=SOURCE, rng=random.Random(0)))
