"""Check that the committed results and the README agree with each other."""

import json
import re

import numpy as np
import pandas as pd
import pytest

import run
from src import detection as det
from tests.conftest import ROOT

RESULTS = ROOT / "results"


def test_first_version_reproduces():
    _, original, _, embeddings, y, _ = run.load()
    got = run.reproduce_first_version(original, embeddings, y).set_index(["features", "model"])
    assert got.f1["16 features", "SVM (RBF)"] == pytest.approx(0.6217, abs=5e-5)
    assert got.auc["16 features", "SVM (RBF)"] == pytest.approx(0.8403, abs=1e-3)
    assert got.f1["Combined (400)", "Logistic Regression"] == pytest.approx(0.6446, abs=5e-5)


def test_saved_predictions_match_saved_metrics():
    held = pd.read_csv(RESULTS / "heldout_predictions.csv")
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    assert held.groupby("prompt_id").fold.nunique().max() == 1
    got = det.summary(det.is_bad(held.quality_label), held.score.to_numpy())
    for name, value in got.items():
        assert value == pytest.approx(metrics[name], abs=5e-3), name


def test_saved_thresholds_match_saved_predictions():
    held = pd.read_csv(RESULTS / "heldout_predictions.csv")
    for row in pd.read_csv(RESULTS / "thresholds.csv").itertuples():
        got = det.rates_at(held.quality_label.to_numpy(), held.score.to_numpy(), row.threshold)
        np.testing.assert_allclose([got["precision"], got["recall"], got["fpr"]],
                                   [row.precision, row.recall, row.fpr], atol=5e-3)


def test_readme_numbers_match_results():
    readme = (ROOT / "README.md").read_text()
    rows = [[c.strip(" *") for c in line.split("|")[1:-1]]
            for line in readme.splitlines() if line.startswith("|")]
    scores = {(r[0], r[1].lower()): r[-1] for r in rows if len(r) == 5}
    names = {"Logistic Regression": "logistic regression", "SVM (RBF)": "svm", "Random Forest": "random forest"}
    checked = 0
    for row in pd.read_csv(RESULTS / "comparison.csv").itertuples():
        shown = scores.get((row.features, names.get(row.model)))
        if shown:
            assert float(shown) == pytest.approx(row.prompt_split_corrected_f1, abs=5e-4)
            checked += 1
    assert checked == 9
    for row in pd.read_csv(RESULTS / "thresholds.csv").itertuples():
        shown = next((r for r in rows if r[0] == f"{row.threshold:.1f}"), None)
        if shown:
            real = [row.precision, row.recall, row.fpr_correct, row.fpr_partial]
            assert [float(c.strip("%")) for c in shown[1:]] == pytest.approx([100 * v for v in real], abs=0.5)


def test_readme_files_exist_and_style_holds():
    readme = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\((?!http|#)([^)]+)\)", readme):
        assert (ROOT / link).exists(), link
    assert "\u2014" not in readme
