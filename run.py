"""Rebuild every number and figure in the README.

    python run.py

Reads data/ and outputs/embeddings.npy. Writes results/. Takes a few minutes.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import detection as det
from src import figures
from src.features import extract_all_features
from src.models import FEATURE_COLS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load():
    raw = pd.read_csv(ROOT / "data/raw/master_dataset_1200records.csv")
    original = pd.read_csv(ROOT / "data/processed/features_original.csv")
    embeddings = np.load(ROOT / "outputs/embeddings.npy")
    assert len(raw) == len(original) == len(embeddings) == 1200
    assert (raw.record_id == original.record_id).all()
    features = extract_all_features(raw)
    y = raw.quality_label.map(det.LABELS.index).to_numpy()
    return raw, original, features, embeddings, y, raw.prompt_id.to_numpy()


def reproduce_first_version(original, embeddings, y):
    """The first evaluation, kept as it was: one 80/20 row split, PCA on all rows."""
    X = original[FEATURE_COLS].to_numpy(np.float32)
    pca = PCA(det.N_PCA, random_state=det.SEED).fit_transform(embeddings)
    runs = [
        ("16 features", "SVM (RBF)", X),
        ("16 features", "Logistic Regression", X),
        ("Embeddings (384)", "Logistic Regression", embeddings),
        ("PCA-138", "Logistic Regression", pca),
        ("Combined (400)", "Logistic Regression", np.hstack([X, embeddings])),
    ]
    rows = []
    for name, model_name, data in runs:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
        scaler = StandardScaler().fit(data[tr])
        model = (
            SVC(probability=True, random_state=det.SEED)
            if model_name.startswith("SVM")
            else det.LogisticRegression(max_iter=2000, random_state=det.SEED)
        ).fit(scaler.transform(data[tr]), y[tr])
        proba = model.predict_proba(scaler.transform(data[te]))
        rows.append({
            "features": name,
            "model": model_name,
            "f1": f1_score(y[te], model.predict(scaler.transform(data[te])), average="weighted"),
            "auc": roc_auc_score(y[te], proba, multi_class="ovr", average="macro"),
        })
    return pd.DataFrame(rows)


def compare_feature_sets(original, features, embeddings, y, groups):
    """Weighted F1 for each feature set under row folds and prompt folds."""
    old = original[FEATURE_COLS].to_numpy(float)
    new = features[FEATURE_COLS].to_numpy(float)
    length = [FEATURE_COLS.index(c) for c in det.LENGTH_COLS]
    rest = [i for i in range(len(FEATURE_COLS)) if i not in length]
    pca_only = lambda: det.logistic(slice(0, 384))
    pca_plus = lambda: det.logistic(slice(16, 400))
    # name, model name, model, first-version columns, corrected columns
    runs = [
        ("Always one class", "Majority", det.majority, old, new),
        ("Length only (3)", "Logistic Regression", det.logistic, old[:, length], new[:, length]),
        ("16 features", "Logistic Regression", det.logistic, old, new),
        ("16 features", "SVM (RBF)", det.svm, old, new),
        ("16 features", "Random Forest", det.forest, old, new),
        ("16 features minus length (13)", "Logistic Regression", det.logistic, old[:, rest], new[:, rest]),
        ("Embeddings (384)", "Logistic Regression", det.logistic, embeddings, embeddings),
        ("PCA-138", "Logistic Regression", pca_only, embeddings, embeddings),
        ("Combined (400)", "Logistic Regression", det.logistic,
         np.hstack([old, embeddings]), np.hstack([new, embeddings])),
        ("16 features + PCA-138 (154)", "Logistic Regression", pca_plus,
         np.hstack([old, embeddings]), np.hstack([new, embeddings])),
    ]
    rows = []
    for name, model_name, make, first, corrected in runs:
        row_f1, _ = det.cv_f1(make, first, y, groups, by_prompt=False)
        old_f1, _ = det.cv_f1(make, first, y, groups, by_prompt=True)
        new_f1, new_sd = det.cv_f1(make, corrected, y, groups, by_prompt=True)
        rows.append({
            "features": name, "model": model_name,
            "row_split_f1": row_f1, "prompt_split_f1": old_f1,
            "prompt_split_corrected_f1": new_f1, "sd": new_sd,
        })
        print(f"  {name:32s}{model_name:22s}{row_f1:.4f}  {old_f1:.4f}  {new_f1:.4f}", flush=True)
    for name, data in [
        ("16 features", new), ("Embeddings (384)", embeddings),
        ("Combined (400)", np.hstack([new, embeddings])),
    ]:
        f1, sd = det.cv_f1(det.logistic, data, y, groups, by_prompt=True, tune=True)
        rows.append({"features": f"{name}, tuned", "model": "Logistic Regression",
                     "prompt_split_corrected_f1": f1, "sd": sd})
        print(f"  {name + ', tuned':32s}{'Logistic Regression':38s}{f1:.4f}", flush=True)
    return pd.DataFrame(rows)


def data_facts(raw, original, features, y, groups):
    """Facts about the data that explain the scores."""
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    longest = raw.loc[raw.groupby("prompt_id").response_length.idxmax(), "quality_label"]
    long = raw[raw.response_length > 300]
    return {
        "first_split_test_rows_with_a_sibling_in_train": float(np.isin(groups[te], groups[tr]).mean()),
        "prompts_where_the_correct_answer_is_longest": int((longest == "correct").sum()),
        "answers_over_300_characters": len(long),
        "of_those_correct": int((long.quality_label == "correct").sum()),
        "negations_first_version": int(original.negation_count.sum()),
        "negations_whole_words": int(features.negation_count.sum()),
    }


def breakdown(frame, column):
    """False positive rate and recall at threshold 0.5 for each value of *column*."""
    rows = []
    for value, part in frame.groupby(column, observed=True):
        r = det.rates_at(part.quality_label.to_numpy(), part.score.to_numpy(), 0.5)
        rows.append({
            "group": column, "value": value,
            "fpr": r["fpr"], "fpr_correct": r["fpr_correct"], "recall": r["recall"],
            "correct_answers": int((part.quality_label == "correct").sum()),
            "bad_answers": int(det.is_bad(part.quality_label).sum()),
        })
    return rows


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(exist_ok=True)
    raw, original, features, embeddings, y, groups = load()
    features.to_csv(ROOT / "data/processed/features_dataset.csv", index=False)
    save = lambda df, name: df.round(4).to_csv(OUT / name, index=False)

    print("1. First version, one row split")
    first = reproduce_first_version(original, embeddings, y)
    save(first, "first_version.csv")
    print(first.round(4).to_string(index=False))

    # float32 is kept above to match the first version. Below, float64 makes the
    # solver reach the same answer on every CPU.
    embeddings = embeddings.astype(float)

    print("2. Row folds, prompt folds, prompt folds with corrected features")
    comparison = compare_feature_sets(original, features, embeddings, y, groups)
    save(comparison, "comparison.csv")

    print("3. Detection view")
    X = features[FEATURE_COLS].to_numpy(float)
    proba, fold = det.heldout_proba(det.logistic, X, y, groups)
    score, labels = det.flag_score(proba), raw.quality_label.to_numpy()
    bad, predicted = det.is_bad(labels), proba.argmax(1)
    length = X[:, [FEATURE_COLS.index(c) for c in det.LENGTH_COLS]]
    length_score = det.flag_score(det.heldout_proba(det.logistic, length, y, groups)[0])

    held = raw[["record_id", "prompt_id", "domain", "complexity", "quality_label"]].assign(
        predicted_label=np.array(det.LABELS)[predicted], score=score, fold=fold,
        **{f"p_{name}": proba[:, i] for i, name in enumerate(det.LABELS)},
    )
    save(held, "heldout_predictions.csv")
    save(pd.DataFrame([det.rates_at(labels, score, t) for t in THRESHOLDS]), "thresholds.csv")
    calibration = det.calibration_table(bad, score)
    save(calibration, "calibration.csv")
    transfer = pd.concat(
        [det.threshold_transfer(det.logistic, X, y, groups, f) for f in (0.05, 0.01)]
    )
    save(transfer, "threshold_transfer.csv")

    held["length"] = pd.cut(raw.response_length, [0, 100, 200, 300, 10_000],
                            labels=["up to 100", "101 to 200", "201 to 300", "over 300"])
    save(pd.DataFrame(sum((breakdown(held, c) for c in ("domain", "complexity", "length")), [])),
         "breakdown.csv")

    text = held.assign(prompt=raw.prompt, response=raw.response)
    wrong_flags = text[labels == "correct"].nlargest(5, "score").assign(mistake="good answer flagged")
    misses = text[labels == "incorrect"].nsmallest(5, "score").assign(mistake="wrong answer missed")
    save(pd.concat([wrong_flags, misses])[
        ["mistake", "record_id", "domain", "quality_label", "predicted_label", "score", "prompt", "response"]
    ], "confident_mistakes.csv")

    both = np.hstack([X, embeddings])
    combined = det.heldout_proba(det.logistic, both, y, groups)[0].argmax(1)
    combined_tuned = det.heldout_proba(det.logistic, both, y, groups, tune=True)[0].argmax(1)
    f1 = lambda p, i: f1_score(y[i], p[i], average="weighted")
    everything = np.arange(len(y))
    gap = lambda i: f1(combined, i) - f1(predicted, i)
    gap_tuned = lambda i: f1(combined_tuned, i) - f1(predicted, i)
    metrics = {
        "model": "Logistic Regression, 16 features, prompt-grouped folds",
        "answers": len(y),
        "f1": f1(predicted, everything),
        "f1_interval": det.bootstrap_by_prompt(groups, lambda i: f1(predicted, i)),
        "combined_minus_16_f1": gap(everything),
        "combined_minus_16_interval": det.bootstrap_by_prompt(groups, gap),
        "combined_tuned_minus_16_f1": gap_tuned(everything),
        "combined_tuned_minus_16_interval": det.bootstrap_by_prompt(groups, gap_tuned),
        **det.summary(bad, score),
        "auc_interval": det.bootstrap_by_prompt(groups, lambda i: roc_auc_score(bad[i], score[i])),
        "length_only": det.summary(bad, length_score),
        "data": data_facts(raw, original, features, y, groups),
        "confusion": confusion_matrix(y, predicted).tolist(),
        "confusion_labels": det.LABELS,
    }
    (OUT / "metrics.json").write_text(json.dumps(figures.rounded(metrics), indent=2) + "\n")
    print(json.dumps(figures.rounded(metrics), indent=1))

    print("4. Figures")
    figures.draw_all(OUT / "figures", raw, comparison, score, calibration, labels)
    print(f"Done. Results are in {OUT}")


if __name__ == "__main__":
    main()
