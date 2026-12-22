"""Test the rankings on real ChatGPT answers. Rebuilds results/real/.

    python run_real.py          # both halves
    python run_real.py dev      # only the half used for building

The first half (dev) was used to build and choose. The second half (test) was
kept closed until docs/closed_half_plan.md was written and committed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.triage import data, metrics, rank

OUT = Path("results/real")
BASELINE = "Words"  # the strongest ranking that asks no model
FINAL = "Words, text features, all checks"  # what the closed half decides on


def load(split: str) -> pd.DataFrame:
    df = data.load()
    df = df[df.split == split].set_index("row")
    df = df.join(data.text_features(df)).join(rank.replies(split))
    if df.isna().any().any():
        raise ValueError("some answers have no saved replies")
    return df


def table(bad: np.ndarray, scores: dict) -> pd.DataFrame:
    rows = []
    for name, score in scores.items():
        low, high = metrics.bootstrap(bad, lambda r: metrics.recall_at(bad[r], score[r]))
        against = metrics.gap(bad, score, scores[BASELINE])
        rows.append({
            "ranking": name, **metrics.summary(bad, score), "found_low": low, "found_high": high,
            "more_than_baseline": against["gap"], "more_low": against["low"], "more_high": against["high"],
        })
    return pd.DataFrame(rows).round(4)


def main(splits) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load("dev")
    for split in splits:
        test = None if split == "dev" else load("test")
        df = dev if test is None else test
        bad = df.bad.to_numpy()
        scores = rank.scores(dev, test)
        result = table(bad, scores)
        result.to_csv(OUT / f"rankings_{split}.csv", index=False)
        odd = rank.disputed(df)
        for name, keep in (("stock_phrases", df.stock_phrase == 0), ("disputed_labels", ~odd)):
            keep = keep.to_numpy()
            without = table(bad[keep], {k: v[keep] for k, v in scores.items()})
            without.to_csv(OUT / f"rankings_{split}_without_{name}.csv", index=False)
        df.loc[odd, ["bad", "prompt", "response"]].rename(columns={"bad": "human_said_bad"}).to_csv(
            OUT / f"disputed_labels_{split}.csv")
        facts = {
            "answers": len(df), "bad": int(bad.sum()), "stock_phrase_share": round(float(df.stock_phrase.mean()), 4),
            "human_said_bad_but_all_checks_said_fine": int((odd & (df.bad == 1)).sum()),
            "human_said_fine_but_all_checks_said_bad": int((odd & (df.bad == 0)).sum()),
            "judge_seconds": round(float(df.judge_seconds.median()), 2),
            "big_judge_seconds": round(float(df.big_judge_seconds.median()), 2),
            "repeat_seconds": round(float(df.repeat_seconds.median()), 2),
        }
        (OUT / f"facts_{split}.json").write_text(json.dumps(facts, indent=2) + "\n")
        print(f"\n{split}: {facts}\n")
        print(result[["ranking", "found_reading_20pct", "found_low", "found_high",
                      "more_than_baseline", "more_low", "more_high", "auc"]].to_string(index=False))
        final = result.set_index("ranking").loc[FINAL]
        verdict = "beats" if final.more_low > 0 else "does not clearly beat"
        print(f"\n{FINAL!r} {verdict} {BASELINE!r} on {split}.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev", "test"])
