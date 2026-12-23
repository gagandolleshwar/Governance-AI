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
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from src.triage import data, metrics, rank

OUT = Path("results/real")
BASELINE = "Words"  # the strongest ranking that asks no model
CHEAP = "Words, text features"  # everything that asks no model
FINAL = "Words, text features, all checks"  # what the closed half decides on
SEEDS = 10


def load(split: str) -> pd.DataFrame:
    df = data.load()
    df = df[df.split == split].set_index("row")
    df = df.join(data.text_features(df)).join(rank.replies(split))
    if df.isna().any().any():
        raise ValueError("some answers have no saved replies")
    return df


def table(bad: np.ndarray, scores: dict) -> pd.DataFrame:
    """One line per ranking. *scores* holds a list of score sets for each, and the results are averaged."""
    names = list(scores)
    found = lambda rows: [np.mean([metrics.recall_at(bad[rows], s[rows]) for s in scores[name]]) for name in names]
    draws = metrics.resample(bad, found)
    base = names.index(BASELINE)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    more_low, more_high = np.percentile(draws - draws[:, [base]], [2.5, 97.5], axis=0)
    rows = [pd.DataFrame([metrics.summary(bad, s) for s in scores[name]]).mean() for name in names]
    result = pd.DataFrame(rows).assign(
        ranking=names, found_low=low, found_high=high,
        more_than_baseline=lambda t: t.found_reading_20pct - t.found_reading_20pct.iloc[base],
        more_low=more_low, more_high=more_high)
    return result.set_index("ranking")


MEASURES = {
    "found_reading_10pct": lambda bad, score: metrics.recall_at(bad, score, 0.1),
    "found_reading_20pct": lambda bad, score: metrics.recall_at(bad, score, 0.2),
    "found_reading_30pct": lambda bad, score: metrics.recall_at(bad, score, 0.3),
    "auc": roc_auc_score,
}


def gain(bad: np.ndarray, scores: dict, against: str, measure: str) -> dict:
    """The final setup against another ranking, on the same answers."""
    value, pairs = MEASURES[measure], list(zip(scores[FINAL], scores[against]))
    gap = lambda r: np.mean([value(bad[r], new[r]) - value(bad[r], old[r]) for new, old in pairs])
    low, high = np.percentile(metrics.resample(bad, gap), [2.5, 97.5])
    return {"final_setup_against": against, "measure": measure,
            "gap": gap(np.arange(len(bad))), "low": low, "high": high}


def score(dev: pd.DataFrame, test: pd.DataFrame = None) -> dict:
    """The dev half is cut into folds, and one cut can be lucky, so it is scored with SEEDS different cuts."""
    if test is None:
        fixed = rank.fixed_scores(dev)
        runs = Parallel(n_jobs=-1)(delayed(rank.held_out_scores)(dev, seed) for seed in range(SEEDS))
    else:
        fixed, runs = rank.fixed_scores(test), [rank.learned_scores(dev, test)]
    return {**{k: [v] for k, v in fixed.items()}, **{k: [run[k] for run in runs] for k in runs[0]}}


def main(splits) -> None:
    dev = load("dev")
    for split in splits:
        test = None if split == "dev" else load("test")
        df = dev if test is None else test
        scores = score(dev, test)
        odd = rank.disputed(df)
        everything = pd.Series(True, index=df.index)
        cuts = {"": everything, "_without_stock_phrases": df.stock_phrase == 0, "_without_disputed_labels": ~odd}
        tables = Parallel(n_jobs=-1)(
            delayed(table)(df.bad.to_numpy()[keep], {k: [s[keep] for s in v] for k, v in scores.items()})
            for keep in (cut.to_numpy() for cut in cuts.values()))
        # Against words alone, then against everything cheap. The second gap is what the checks add.
        gains = pd.DataFrame(Parallel(n_jobs=-1)(
            delayed(gain)(df.bad.to_numpy(), scores, against, measure)
            for against in (BASELINE, CHEAP) for measure in MEASURES))
        facts = {
            "answers": len(df), "bad": int(df.bad.sum()), "stock_phrase_share": round(float(df.stock_phrase.mean()), 4),
            "human_said_bad_but_all_checks_said_fine": int((odd & (df.bad == 1)).sum()),
            "human_said_fine_but_all_checks_said_bad": int((odd & (df.bad == 0)).sum()),
            "judge_seconds": round(float(df.judge_seconds.median()), 2),
            "big_judge_seconds": round(float(df.big_judge_seconds.median()), 2),
            "repeat_seconds": round(float(df.repeat_seconds.median()), 2),
        }

        OUT.mkdir(parents=True, exist_ok=True)
        for name, result in zip(cuts, tables):
            result.round(4).to_csv(OUT / f"rankings_{split}{name}.csv")
        gains.round(4).to_csv(OUT / f"gain_{split}.csv", index=False)
        df.loc[odd, ["bad", "prompt", "response"]].rename(columns={"bad": "human_said_bad"}).to_csv(
            OUT / f"disputed_labels_{split}.csv")
        (OUT / f"facts_{split}.json").write_text(json.dumps(facts, indent=2) + "\n")

        print(f"\n{split}: {facts}\n")
        shown = ["found_reading_20pct", "found_low", "found_high", "more_than_baseline", "more_low", "more_high", "auc"]
        print(tables[0][shown].round(4).to_string())
        print("\n" + gains.round(4).to_string(index=False))
        final = tables[0].loc[FINAL]
        passed = final.more_than_baseline > 0 and final.more_low > 0
        print(f"\n{split}: {FINAL!r} {'beats' if passed else 'does not clearly beat'} {BASELINE!r}.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev", "test"])
