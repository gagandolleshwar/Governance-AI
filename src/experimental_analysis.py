"""
Experimental Analysis Module - suggested by my professor
========================================================

Contains functions for three experiments that supplement the baseline project:

1. PCA with ~90% variance retention + t-SNE
2. 3D visualizations (t-SNE and UMAP)
3. High-dimensional classification (embeddings-only, PCA-reduced, combined)

All outputs go to outputs/experimental/ to keep the baseline untouched.
"""

import os
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

RANDOM_STATE = 42
EXP_DIR = "outputs/experimental"

FEATURE_COLS = [
    "response_length", "prompt_length", "length_ratio", "word_count",
    "keyword_overlap_ratio", "hedge_word_count", "negation_count",
    "contains_numeric", "flesch_reading_ease",
    "domain_science", "domain_math", "domain_history", "domain_general_knowledge",
    "complexity_low", "complexity_medium", "complexity_high",
]


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 - PCA 90% Variance + t-SNE
# ═══════════════════════════════════════════════════════════════════════════

def find_pca_threshold(embeddings: np.ndarray, threshold: float = 0.90) -> Tuple[int, np.ndarray, PCA]:
    """Fit full PCA and find the number of components for a given variance threshold.

    Args:
        embeddings: Raw embedding array (1200, 384).
        threshold:  Cumulative variance fraction to target (default 0.90).

    Returns:
        (n_components, cumulative_variance_array, fitted_pca_object)
    """
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(embeddings)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.argmax(cumulative >= threshold)) + 1
    print(f"▸ PCA threshold analysis:")
    print(f"  Target variance: {threshold*100:.0f}%")
    print(f"  Components needed: {n_components}")
    print(f"  Actual variance retained: {cumulative[n_components-1]*100:.2f}%")
    print(f"  (Baseline was 50 components → {cumulative[49]*100:.2f}%)")
    return n_components, cumulative, pca_full


def plot_pca_variance_comparison(
    cumulative: np.ndarray,
    n_90: int,
    save_dir: str = EXP_DIR,
) -> str:
    """Plot cumulative variance curve highlighting both 50-component and 90% thresholds.

    Args:
        cumulative: Cumulative explained variance ratio array.
        n_90:       Number of components for 90% variance.
        save_dir:   Directory to save the plot.

    Returns:
        Path to saved plot.
    """
    ensure_dir(save_dir)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(range(1, len(cumulative) + 1), cumulative * 100, color="#2980b9", linewidth=2)

    # Mark the 50-component baseline
    ax.axvline(x=50, color="#e74c3c", linestyle="--", alpha=0.7, linewidth=1.5)
    ax.axhline(y=cumulative[49] * 100, color="#e74c3c", linestyle=":", alpha=0.5)
    ax.annotate(
        f"Baseline: 50 comps → {cumulative[49]*100:.1f}%",
        xy=(50, cumulative[49] * 100), xytext=(80, cumulative[49] * 100 - 8),
        arrowprops=dict(arrowstyle="->", color="#e74c3c"), fontsize=10, color="#e74c3c",
    )

    # Mark the 90% threshold
    ax.axvline(x=n_90, color="#27ae60", linestyle="--", alpha=0.7, linewidth=1.5)
    ax.axhline(y=90, color="#27ae60", linestyle=":", alpha=0.5)
    ax.annotate(
        f"90% target: {n_90} comps → {cumulative[n_90-1]*100:.1f}%",
        xy=(n_90, 90), xytext=(n_90 + 30, 83),
        arrowprops=dict(arrowstyle="->", color="#27ae60"), fontsize=10, color="#27ae60",
    )

    ax.set_xlabel("Number of PCA Components", fontsize=12)
    ax.set_ylabel("Cumulative Explained Variance (%)", fontsize=12)
    ax.set_title("PCA - How Many Components for 90% Variance?", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    path = os.path.join(save_dir, "pca_variance_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✔ Saved PCA variance comparison → {path}")
    return path


def pca_reduce(embeddings: np.ndarray, n_components: int) -> Tuple[np.ndarray, PCA]:
    """Apply PCA to reduce embeddings to n_components dimensions.

    Args:
        embeddings:   Raw (1200, 384) array.
        n_components: Target dimensionality.

    Returns:
        (reduced_array, fitted_pca)
    """
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    reduced = pca.fit_transform(embeddings)
    print(f"✔ PCA reduced: {embeddings.shape} → {reduced.shape}  "
          f"(variance retained: {pca.explained_variance_ratio_.sum()*100:.2f}%)")
    return reduced, pca


def run_tsne(data: np.ndarray, n_components: int = 2, perplexity: int = 30) -> np.ndarray:
    """Run t-SNE dimensionality reduction.

    Args:
        data:         Input array (n_samples, n_features).
        n_components: 2 or 3.
        perplexity:   t-SNE perplexity parameter.

    Returns:
        Reduced array of shape (n_samples, n_components).
    """
    print(f"▸ Running t-SNE ({data.shape[1]} → {n_components}D, perplexity={perplexity}) …")
    tsne = TSNE(n_components=n_components, perplexity=perplexity,
                max_iter=1000, random_state=RANDOM_STATE, verbose=0)
    result = tsne.fit_transform(data)
    print(f"✔ t-SNE done - shape: {result.shape}")
    return result


def run_umap(data: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Run UMAP dimensionality reduction.

    Args:
        data:         Input array (n_samples, n_features).
        n_components: 2 or 3.

    Returns:
        Reduced array of shape (n_samples, n_components).
    """
    import umap
    print(f"▸ Running UMAP ({data.shape[1]} → {n_components}D) …")
    reducer = umap.UMAP(n_components=n_components, n_neighbors=15,
                        min_dist=0.1, random_state=RANDOM_STATE)
    result = reducer.fit_transform(data)
    print(f"✔ UMAP done - shape: {result.shape}")
    return result


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 - 2D vs 3D Visualization
# ═══════════════════════════════════════════════════════════════════════════

LABEL_COLORS = {
    "correct":      "#4ade80",
    "partial":      "#60a5fa",
    "incorrect":    "#f87171",
    "needs_review": "#fbbf24",
}
LABEL_ORDER = ["correct", "partial", "incorrect", "needs_review"]


def plot_2d_scatter(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
) -> str:
    """Create and save a 2D scatter plot colored by quality label.

    Args:
        coords:    (n, 2) array of 2D coordinates.
        labels:    Array of quality label strings.
        title:     Plot title.
        save_path: Path to save PNG.

    Returns:
        Path to saved file.
    """
    ensure_dir(os.path.dirname(save_path))
    fig, ax = plt.subplots(figsize=(12, 8))
    for lbl in LABEL_ORDER:
        mask = labels == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=LABEL_COLORS[lbl], label=lbl, s=10, alpha=0.6)
    ax.legend(fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✔ Saved 2D plot → {save_path}")
    return save_path


def plot_3d_interactive(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
) -> str:
    """Create and save an interactive 3D scatter plot (Plotly HTML).

    Args:
        coords:    (n, 3) array of 3D coordinates.
        labels:    Array of quality label strings.
        title:     Plot title.
        save_path: Path to save HTML file.

    Returns:
        Path to saved file.
    """
    ensure_dir(os.path.dirname(save_path))
    df = pd.DataFrame({
        "x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2],
        "quality_label": labels,
    })
    fig = px.scatter_3d(
        df, x="x", y="y", z="z",
        color="quality_label",
        color_discrete_map=LABEL_COLORS,
        category_orders={"quality_label": LABEL_ORDER},
        opacity=0.65,
        title=title,
        template="plotly_dark",
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(
        height=700, width=900,
        scene=dict(
            xaxis_title="Dim 1", yaxis_title="Dim 2", zaxis_title="Dim 3",
        ),
    )
    fig.write_html(save_path)
    print(f"✔ Saved 3D interactive plot → {save_path}")
    return save_path


def plot_3d_static(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
) -> str:
    """Create and save a static 3D scatter plot (PNG snapshot).

    Args:
        coords:    (n, 3) array of 3D coordinates.
        labels:    Array of quality label strings.
        title:     Plot title.
        save_path: Path to save PNG.

    Returns:
        Path to saved file.
    """
    ensure_dir(os.path.dirname(save_path))
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    for lbl in LABEL_ORDER:
        mask = labels == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                   c=LABEL_COLORS[lbl], label=lbl, s=8, alpha=0.55)
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Dim 1", fontsize=9)
    ax.set_ylabel("Dim 2", fontsize=9)
    ax.set_zlabel("Dim 3", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✔ Saved 3D static plot → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 - High-Dimensional Classification
# ═══════════════════════════════════════════════════════════════════════════

def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    feature_set_name: str,
    le: LabelEncoder,
) -> Dict[str, Any]:
    """Train LR, RF, SVM on a feature set and return metrics.

    Args:
        X:                Feature matrix (n_samples, n_features).
        y:                Encoded class labels.
        feature_set_name: Name string for logging.
        le:               Fitted LabelEncoder.

    Returns:
        Dict with keys per model, each containing cv_f1, test_f1, test_auc, report.
    """
    print(f"\n{'═'*60}")
    print(f"  Feature Set: {feature_set_name}  -  shape {X.shape}")
    print(f"{'═'*60}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    n_classes = len(le.classes_)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM (RBF)":           SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }

    results = {}
    for name, model in models.items():
        needs_scaling = name != "Random Forest"
        Xtr = X_train_scaled if needs_scaling else X_train
        Xte = X_test_scaled if needs_scaling else X_test

        # Cross-validation
        cv_scores = cross_val_score(model, Xtr, y_train, cv=5, scoring="f1_weighted")
        cv_f1 = cv_scores.mean()

        # Fit and predict
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_proba = model.predict_proba(Xte)

        test_f1 = f1_score(y_test, y_pred, average="weighted")
        test_auc = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted")
        report = classification_report(y_test, y_pred, target_names=le.classes_)

        print(f"\n  {name}")
        print(f"    CV F1:   {cv_f1:.4f} ± {cv_scores.std():.4f}")
        print(f"    Test F1: {test_f1:.4f}")
        print(f"    AUC:     {test_auc:.4f}")

        results[name] = {
            "cv_f1": cv_f1,
            "cv_std": cv_scores.std(),
            "test_f1": test_f1,
            "test_auc": test_auc,
            "report": report,
        }

    return results


def build_comparison_table(all_results: Dict[str, Dict]) -> pd.DataFrame:
    """Build a summary DataFrame comparing all feature sets and models.

    Args:
        all_results: Dict keyed by feature_set_name, values from train_and_evaluate.

    Returns:
        DataFrame with columns: Feature Set, Model, CV F1, Test F1, AUC
    """
    rows = []
    for fs_name, model_results in all_results.items():
        for model_name, metrics in model_results.items():
            rows.append({
                "Feature Set": fs_name,
                "Model": model_name,
                "CV F1": f"{metrics['cv_f1']:.4f}",
                "Test F1": f"{metrics['test_f1']:.4f}",
                "AUC": f"{metrics['test_auc']:.4f}",
            })
    return pd.DataFrame(rows)
