"""
Phase 7 — Clustering Module
=============================

Applies K-Means clustering to the PCA-reduced embeddings (50 dims) to
discover natural quality groupings and compare them to known quality labels.

Functions:
    run_kmeans(embeddings, k)            → cluster labels array
    elbow_analysis(embeddings, k_range)  → dict of inertias + silhouette scores
    plot_elbow(results, save_path)       → saves elbow_plot.png
    cluster_label_alignment(labels, clusters, quality_labels) → crosstab DataFrame

Input:
    outputs/embeddings_pca50.npy         — shape (1200, 50), float32
    data/processed/embeddings_metadata.csv

Output:
    data/processed/cluster_assignments.csv  — record_id, prompt_id,
                                              quality_label, quality_score,
                                              cluster_id
    outputs/plots/elbow_plot.png
"""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE: int = 42


# ═══════════════════════════════════════════════════════════════════════════
# Core Clustering
# ═══════════════════════════════════════════════════════════════════════════

def run_kmeans(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Fit K-Means with k clusters and return cluster label array.

    Args:
        embeddings: 2D numpy array of shape (n_samples, n_features).
        k:          Number of clusters.

    Returns:
        1D numpy array of int cluster labels, shape (n_samples,).
    """
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    inertia = kmeans.inertia_
    sil = silhouette_score(embeddings, labels)
    print(f"  k={k:2d}  |  inertia={inertia:,.1f}  |  silhouette={sil:.4f}")
    return labels, kmeans


# ═══════════════════════════════════════════════════════════════════════════
# Elbow Analysis
# ═══════════════════════════════════════════════════════════════════════════

def elbow_analysis(
    embeddings: np.ndarray,
    k_range: range = range(2, 11),
) -> Dict[str, List]:
    """Run K-Means for each k in k_range and collect inertia + silhouette.

    Args:
        embeddings: 2D numpy array of shape (n_samples, n_features).
        k_range:    Iterable of k values to try.

    Returns:
        Dict with keys: 'k', 'inertia', 'silhouette'
    """
    print(f"▸ Elbow analysis — k from {min(k_range)} to {max(k_range)} …")
    print(f"  {'k':>3}  |  {'inertia':>14}  |  {'silhouette':>10}")
    print("  " + "-" * 40)

    results: Dict[str, List] = {"k": [], "inertia": [], "silhouette": []}

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        cluster_labels = km.fit_predict(embeddings)
        sil = silhouette_score(embeddings, cluster_labels)
        print(f"  k={k:2d}  |  inertia={km.inertia_:>14,.1f}  |  silhouette={sil:.4f}")
        results["k"].append(k)
        results["inertia"].append(km.inertia_)
        results["silhouette"].append(sil)

    best_k = results["k"][int(np.argmax(results["silhouette"]))]
    print(f"\n✔ Elbow analysis complete — best silhouette at k={best_k}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Elbow Plot
# ═══════════════════════════════════════════════════════════════════════════

def plot_elbow(results: Dict[str, List], save_path: str) -> None:
    """Save a two-panel elbow plot: inertia and silhouette score vs k.

    Args:
        results:   Output dict from elbow_analysis().
        save_path: File path to save PNG.
    """
    k_vals = results["k"]
    best_k = k_vals[int(np.argmax(results["silhouette"]))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Inertia (elbow) ──────────────────────────────────────────────────
    axes[0].plot(k_vals, results["inertia"], "o-", color="#2980b9", linewidth=2, markersize=7)
    axes[0].axvline(x=best_k, color="#e74c3c", linestyle="--", alpha=0.7,
                    label=f"Best k={best_k}")
    axes[0].set_xlabel("Number of Clusters (k)", fontsize=12)
    axes[0].set_ylabel("Inertia (within-cluster SSE)", fontsize=12)
    axes[0].set_title("Elbow Method — Inertia vs k", fontsize=13, fontweight="bold")
    axes[0].set_xticks(k_vals)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # ── Silhouette score ─────────────────────────────────────────────────
    axes[1].plot(k_vals, results["silhouette"], "o-", color="#27ae60", linewidth=2, markersize=7)
    axes[1].axvline(x=best_k, color="#e74c3c", linestyle="--", alpha=0.7,
                    label=f"Best k={best_k}")
    axes[1].set_xlabel("Number of Clusters (k)", fontsize=12)
    axes[1].set_ylabel("Silhouette Score", fontsize=12)
    axes[1].set_title("Silhouette Score vs k", fontsize=13, fontweight="bold")
    axes[1].set_xticks(k_vals)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("K-Means Cluster Quality Analysis", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✔ Saved elbow plot → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Cluster-to-Label Alignment
# ═══════════════════════════════════════════════════════════════════════════

def cluster_label_alignment(
    cluster_ids: np.ndarray,
    quality_labels: np.ndarray,
) -> pd.DataFrame:
    """Cross-tabulate discovered cluster IDs against known quality labels.

    Args:
        cluster_ids:    Array of int cluster assignments (n_samples,).
        quality_labels: Array of string quality labels (n_samples,).

    Returns:
        DataFrame — rows = cluster_id, columns = quality_label, values = count.
    """
    df = pd.DataFrame({"cluster_id": cluster_ids, "quality_label": quality_labels})
    crosstab = pd.crosstab(df["cluster_id"], df["quality_label"])
    return crosstab


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def validate_cluster_assignments(df: pd.DataFrame) -> None:
    """Run the validation checklist from PROJECT_PHASES.md.

    Raises AssertionError with descriptive message on failure.
    """
    print("\n▸ Running cluster assignment validation …")
    assert "cluster_id" in df.columns, "cluster_id column missing"
    assert df["cluster_id"].nunique() >= 2, "Need at least 2 distinct clusters"
    assert len(df) == 1200, f"Expected 1200 rows, got {len(df)}"
    assert df.isnull().sum().sum() == 0, "NaN values found in cluster assignments"
    print("✔ All cluster validation checks passed!")
