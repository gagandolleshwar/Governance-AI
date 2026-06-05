"""
Phase 9 — Evaluation Module
==============================

Loads the three trained model pkl files and the features dataset,
reconstructs the same test split (random_state=42, stratify), and
computes all required evaluation metrics.

Functions:
    load_all_models()
    reconstruct_test_split()
    compute_all_metrics()
    error_analysis()
    plot_roc_curves()

Input:
    outputs/models/logistic_regression.pkl
    outputs/models/random_forest.pkl
    outputs/models/svm.pkl
    data/processed/features_dataset.csv

Output:
    outputs/plots/roc_curves.png
    outputs/plots/confusion_matrix_lr.png
    outputs/plots/confusion_matrix_rf.png
    outputs/plots/confusion_matrix_svm.png
    outputs/plots/error_analysis.png
"""

import os
import pickle
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    classification_report, f1_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize

from src.models import (
    load_features, prepare_splits, scale_features,
    FEATURE_COLS, TARGET_COL, MODELS_DIR,
)

PLOTS_DIR: str = "outputs/plots"


# ═══════════════════════════════════════════════════════════════════════════
# Load Models
# ═══════════════════════════════════════════════════════════════════════════

def load_all_models(models_dir: str = MODELS_DIR) -> Dict[str, Dict]:
    """Load all three pkl model payloads from disk.

    Returns:
        Dict keyed by model name: 'logistic_regression', 'random_forest', 'svm'
        Each value has keys: 'model', 'scaler', 'label_encoder', 'feature_cols'
    """
    names = {
        "logistic_regression": "logistic_regression.pkl",
        "random_forest":       "random_forest.pkl",
        "svm":                 "svm.pkl",
    }
    loaded = {}
    for key, fname in names.items():
        path = os.path.join(models_dir, fname)
        with open(path, "rb") as f:
            loaded[key] = pickle.load(f)
        print(f"  ✔ Loaded {key} from {path}")
    return loaded


# ═══════════════════════════════════════════════════════════════════════════
# Reconstruct Test Split
# ═══════════════════════════════════════════════════════════════════════════

def reconstruct_test_split(
    features_csv: str = "data/processed/features_dataset.csv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """Reconstruct the exact same train/test split used in Phase 8.

    Uses identical parameters: test_size=0.2, random_state=42, stratify=y.

    Returns:
        X_train, X_test, y_train, y_test, label_encoder, scaler
    """
    df = load_features(features_csv)
    X_train, X_test, y_train, y_test, le = prepare_splits(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, le, scaler


# ═══════════════════════════════════════════════════════════════════════════
# Compute Metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    models: Dict[str, Dict],
    X_test: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    le: Any,
) -> Dict[str, Dict]:
    """Compute classification report, F1, AUC, y_pred for all 3 models.

    Args:
        models:        Output of load_all_models().
        X_test:        Unscaled test features (for Random Forest).
        X_test_scaled: Scaled test features (for LR and SVM).
        y_test:        True encoded labels.
        le:            Fitted LabelEncoder.

    Returns:
        Dict keyed by model name with keys:
            y_pred, y_proba, f1, auc, report, confusion_matrix
    """
    n_classes  = len(le.classes_)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    results = {}
    for name, payload in models.items():
        model = payload["model"]
        X_in  = X_test if name == "random_forest" else X_test_scaled

        y_pred  = model.predict(X_in)
        y_proba = model.predict_proba(X_in)

        f1  = f1_score(y_test, y_pred, average="weighted")
        auc_score = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted")
        report = classification_report(y_test, y_pred, target_names=le.classes_)
        cm     = confusion_matrix(y_test, y_pred)

        results[name] = {
            "y_pred":          y_pred,
            "y_proba":         y_proba,
            "f1":              f1,
            "auc":             auc_score,
            "report":          report,
            "confusion_matrix": cm,
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# ROC Curves
# ═══════════════════════════════════════════════════════════════════════════

def plot_roc_curves(
    results: Dict[str, Dict],
    y_test: np.ndarray,
    le: Any,
    save_path: str = "outputs/plots/roc_curves.png",
) -> None:
    """Plot one-vs-rest ROC curves for all 3 models in a single figure.

    Args:
        results:   Output of compute_all_metrics().
        y_test:    True encoded class labels.
        le:        Fitted LabelEncoder.
        save_path: Path to save the PNG.
    """
    n_classes  = len(le.classes_)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    MODEL_COLORS  = {"logistic_regression": "#2980b9", "random_forest": "#27ae60", "svm": "#e74c3c"}
    MODEL_LABELS  = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "svm": "SVM (RBF)"}

    fig, axes = plt.subplots(1, n_classes, figsize=(20, 5))

    for cls_idx, cls_name in enumerate(le.classes_):
        ax = axes[cls_idx]

        for model_name, res in results.items():
            fpr, tpr, _ = roc_curve(y_test_bin[:, cls_idx], res["y_proba"][:, cls_idx])
            roc_auc     = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=MODEL_COLORS[model_name], linewidth=2,
                    label=f'{MODEL_LABELS[model_name]} (AUC={roc_auc:.3f})')

        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(f'ROC — "{cls_name}"', fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle("One-vs-Rest ROC Curves by Quality Class", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✔ Saved ROC curves → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Error Analysis
# ═══════════════════════════════════════════════════════════════════════════

def error_analysis(
    best_model_name: str,
    results: Dict[str, Dict],
    df_raw: pd.DataFrame,
    X_test_idx: np.ndarray,
    y_test: np.ndarray,
    le: Any,
    save_path: str = "outputs/plots/error_analysis.png",
) -> pd.DataFrame:
    """Analyse misclassifications of the best model by domain and complexity.

    Args:
        best_model_name: Key into results dict.
        results:         compute_all_metrics() output.
        df_raw:          Raw features DataFrame (1200 rows) for domain/complexity.
        X_test_idx:      Integer indices of test samples in df_raw.
        y_test:          True encoded labels.
        le:              Fitted LabelEncoder.
        save_path:       Path for the error analysis PNG.

    Returns:
        DataFrame of misclassified samples.
    """
    y_pred = results[best_model_name]["y_pred"]
    wrong_mask = y_pred != y_test

    df_test = df_raw.iloc[X_test_idx].copy().reset_index(drop=True)
    df_test["true_label"]      = le.inverse_transform(y_test)
    df_test["predicted_label"] = le.inverse_transform(y_pred)
    df_test["correct"]         = ~wrong_mask

    df_wrong = df_test[~df_test["correct"]].copy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1 — Errors by domain
    domain_err = df_wrong["domain"].value_counts()
    domain_tot = df_test["domain"].value_counts()
    domain_rate = (domain_err / domain_tot * 100).round(1)
    axes[0].bar(domain_rate.index, domain_rate.values, color="#e74c3c", alpha=0.8)
    axes[0].set_title("Error Rate by Domain", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Error Rate (%)")
    axes[0].set_xlabel("Domain")
    for i, (v, idx) in enumerate(zip(domain_rate.values, domain_rate.index)):
        axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 2 — Errors by complexity
    comp_err  = df_wrong["complexity"].value_counts()
    comp_tot  = df_test["complexity"].value_counts()
    comp_rate = (comp_err / comp_tot * 100).round(1)
    axes[1].bar(comp_rate.index, comp_rate.values, color="#f39c12", alpha=0.8)
    axes[1].set_title("Error Rate by Complexity", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Error Rate (%)")
    axes[1].set_xlabel("Complexity")
    for i, (v, idx) in enumerate(zip(comp_rate.values, comp_rate.index)):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 3 — Confusion pairs (what gets confused most)
    confusion_pairs = df_wrong.groupby(["true_label", "predicted_label"]).size().sort_values(ascending=False).head(8)
    pair_labels = [f"{t}→{p}" for t, p in confusion_pairs.index]
    axes[2].barh(pair_labels[::-1], confusion_pairs.values[::-1], color="#8e44ad", alpha=0.8)
    axes[2].set_title("Top Confusion Pairs\n(true→predicted)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Count")
    axes[2].grid(True, axis="x", linestyle="--", alpha=0.4)

    model_display = best_model_name.replace("_", " ").title()
    plt.suptitle(f"Error Analysis — {model_display} (Best Model)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✔ Saved error analysis → {save_path}")

    return df_wrong
