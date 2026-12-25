"""Does one score from the word count and the AI check beat each of them alone? Rebuilds results/combined/.

    python run_combined.py         # fits the weights again, then scores the new answers
    python run_combined.py fit     # only the fit, on answers that were already scored

The rule was written in docs/combined_plan.md before the new answers were scored.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_source
from scripts.collect_planted import PAGES
from src.support import ragtruth, source_check
from src.support.pages import Search, as_source, read
from src.triage import metrics

OUT = Path("results/combined")
NAMES = ["Word count", "AI check", "Combined"]
HOLD_ABOVE = -3.3  # for the shop: picked on the 220 good and wrong cases of the first two shops


def real(split: str) -> pd.DataFrame:
    df = ragtruth.load()
    df = df[df.split == split]
    with gzip.open(f"data/source/replies_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        wrong = {r["row"]: r["explained"] for r in map(json.loads, f)}
    return pd.DataFrame([_row(r.source, r.question, r.answer, wrong[r.Index], r.bad, r.source_id)
                         for r in df.itertuples()], index=df.index)


def shop(half: str) -> pd.DataFrame:
    """The good and wrong cases that reached the source check."""
    search = Search(read(PAGES[half]))
    questions = pd.read_csv(f"data/planted/{half}.csv", sep="|", keep_default_na=False).question
    rows = []
    for line in Path(f"data/planted/replies_{half}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["kind"] in ("good", "wrong"):
            q, wrong = questions[r["case"]], [score for kind, score in r["scores"] if kind == "wrong"]
            other = any(f != "unsupported" for f in r["findings"])  # another check stopped it
            rows.append({**_row(as_source(search.find(q)), q, r["draft"], wrong, int(r["kind"] == "wrong"), q),
                         "other": other})
    return pd.DataFrame(rows)


def _row(source, question, answer, wrong, bad, group) -> dict:
    clean = [w or 0.0 for w in wrong] or [0.0]
    return {"missing_words": source_check.missing_words(source, question, answer),
            "new_numbers": source_check.new_numbers(source, question, answer),
            "worst": max(clean), "flagged": sum(w > 0 for w in clean),
            "Combined": source_check.combined(source, question, answer, wrong), "bad": bad, "group": group}


def fit() -> None:
    df = pd.concat([real("dev"), real("test")])
    names = list(source_check.WEIGHTS)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(df[names], df.bad)
    scale, line = model[0], model[1]
    weights = dict(zip(names, line.coef_[0] / scale.scale_))
    start = line.intercept_[0] - (line.coef_[0] * scale.mean_ / scale.scale_).sum()
    print("fitted", {k: round(v, 4) for k, v in weights.items()}, round(start, 4))
    assert all(abs(weights[k] - v) < 1e-3 for k, v in source_check.WEIGHTS.items()), "WEIGHTS are out of date"
    assert abs(start - source_check.START) < 1e-3, "START is out of date"
    # What to expect: score each answer with weights fitted on other questions.
    guess = np.zeros(len(df))
    for train, held in GroupKFold(5).split(df, groups=df.group):
        guess[held] = model.fit(df[names].iloc[train], df.bad.iloc[train]).decision_function(df[names].iloc[held])
    compare(df.assign(Combined=guess)).round(4).to_csv(OUT / "expected.csv")


def compare(df: pd.DataFrame) -> pd.DataFrame:
    """Bad answers found reading 20%, and how far the combined score is ahead of each check alone."""
    bad = df.bad.to_numpy()
    values = {"Word count": df.missing_words.to_numpy(float), "AI check": df.worst.to_numpy(float),
              "Combined": df.Combined.to_numpy(float)}
    found = lambda rows: [metrics.recall_at(bad[rows], values[n][rows], run_source.SHARE) for n in NAMES]
    draws = np.array([found(r) for r in run_source.redraws(df.group)])
    ahead = draws[:, [2]] - draws
    now = np.array(found(np.arange(len(df))))
    return pd.DataFrame({
        "found_reading_20pct": now, "auc": [roc_auc_score(bad, values[n]) for n in NAMES],
        "combined_ahead": now[2] - now, "ahead_low": np.percentile(ahead, 2.5, axis=0),
        "ahead_high": np.percentile(ahead, 97.5, axis=0)}, index=pd.Index(NAMES, name="check"))


def shop_table(df: pd.DataFrame) -> pd.DataFrame:
    held = {"Word count": (df.missing_words > 1) | (df.new_numbers > 0),
            "AI check": (df.worst > 0) | (df.new_numbers > 0), "Combined": df.Combined > HOLD_ABOVE}
    bad = df.bad == 1
    return pd.DataFrame({"wrong_stopped": [int(((held[n] | df.other) & bad).sum()) for n in NAMES], "wrong": bad.sum(),
                         "good_held": [int(((held[n] | df.other) & ~bad).sum()) for n in NAMES],
                         "good": (~bad).sum()}, index=pd.Index(NAMES, name="check"))


def third_table(df: pd.DataFrame) -> pd.DataFrame:
    """The third shop, with its two kinds of wrong answers apart. Its file has the 30 changed facts first."""
    result, wrong = shop_table(df), df[df.bad == 1]
    result.insert(2, "changed_fact_stopped", shop_table(wrong.iloc[:30]).wrong_stopped)
    result.insert(3, "added_claim_stopped", shop_table(wrong.iloc[30:]).wrong_stopped)
    return result


def main(only_fit: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fit()
    tables = {"shop_building": shop_table(pd.concat([shop("build"), shop("closed")]))}
    if not only_fit:
        tables |= {"real": compare(real("fresh")), "shop": third_table(shop("third"))}
    for name, result in tables.items():
        result.round(4).to_csv(OUT / f"{name}.csv")
        print(f"\n{name}\n{result.round(4).to_string()}")


if __name__ == "__main__":
    main(sys.argv[1:] == ["fit"])
