"""Can a local model tell when an answer is not supported by its source? Rebuilds results/source/.

    python run_source.py          # the practice answers and the test answers
    python run_source.py dev      # only the answers used for building

The first run downloads RAGTruth (about 36 MB). The model's replies are saved in data/source/.
The rule was written in docs/source_check_plan.md before the test answers were scored.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.support import ragtruth, source_check
from src.triage import metrics
from src.triage.local_model import yes_margin

OUT = Path("results/source")
BASELINE = "Words missing from the source"
FINAL = "AI check, explains first"
SECONDS = ["whole_seconds", "sentences_seconds", "explained_seconds"]
SHARE = 0.2


def scores(split: str) -> pd.DataFrame:
    """One column per way to rank the answers. A higher score means read it sooner."""
    df = ragtruth.load()
    df = df[df.split == split]
    with gzip.open(f"data/source/replies_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        replies = pd.DataFrame([json.loads(line) for line in f]).set_index("row").loc[df.index]
    cheap = lambda check: [check(r.source, r.question, r.answer) for r in df.itertuples()]
    missing = np.array(cheap(source_check.missing_words), dtype=float)
    total = np.array([len(set(source_check.words(a))) for a in df.answer])
    return pd.DataFrame({
        "Longest first": df.answer.str.len(),
        "New numbers": cheap(source_check.new_numbers),
        "Share of words missing": missing / np.maximum(total, 1),
        BASELINE: missing,
        "AI check, whole answer": [yes_margin(r) for r in replies.whole],
        "AI check, worst sentence": [max(map(yes_margin, r), default=0.0) for r in replies.sentences],
        # A sentence without a verdict counts as neither: 0.
        FINAL: [max((m or 0.0 for m in r), default=0.0) for r in replies.explained],
        "bad": df.bad, "source_id": df.source_id,
        **{c: replies[c] for c in SECONDS},
    }, index=df.index).astype({"New numbers": float})


def redraws(source_id: pd.Series, n: int = 2000, seed: int = 0):
    """Random redraws of the questions. The six answers to one question stay together."""
    groups = list(pd.Series(range(len(source_id))).groupby(source_id.to_numpy()).indices.values())
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def table(df: pd.DataFrame) -> pd.DataFrame:
    names = [c for c in df if c not in ("bad", "source_id", *SECONDS)]
    bad, values = df.bad.to_numpy(), {n: df[n].to_numpy(float) for n in names}
    draws = np.array([[metrics.recall_at(bad[r], values[n][r], SHARE) for n in names] for r in redraws(df.source_id)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    more_low, more_high = np.percentile(draws - draws[:, [names.index(BASELINE)]], [2.5, 97.5], axis=0)
    result = pd.DataFrame([metrics.summary(bad, values[n]) for n in names], index=pd.Index(names, name="ranking"))
    result["found_low"], result["found_high"] = low, high
    result["more_than_baseline"] = result.found_reading_20pct - result.found_reading_20pct[BASELINE]
    result["more_low"], result["more_high"] = more_low, more_high
    return result


def main(splits) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split in splits:
        df = scores(split)
        result = table(df)
        result.round(4).to_csv(OUT / f"rankings_{split}.csv")
        facts = {
            "answers": len(df), "questions": int(df.source_id.nunique()), "bad": int(df.bad.sum()),
            **{c: round(float(df[c].median()), 2) for c in SECONDS},
        }
        (OUT / f"facts_{split}.json").write_text(json.dumps(facts, indent=2) + "\n")
        shown = ["found_reading_20pct", "found_low", "found_high", "more_than_baseline", "more_low", "more_high", "auc"]
        print(f"\n{split}: {facts}\n\n{result[shown].round(4).to_string()}")
        final = result.loc[FINAL]
        print(f"\n{split}: {FINAL!r} {'beats' if final.more_low > 0 else 'does not clearly beat'} {BASELINE!r}.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev", "test"])
