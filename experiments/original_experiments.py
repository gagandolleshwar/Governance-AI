"""
Experimental Runner - suggested by my professor
================================================

Runs all three experiments and saves outputs to outputs/experimental/.
Does NOT modify any baseline files.

This is the first version of the evaluation, kept as it was run. It splits by row
and fits PCA on all rows. See run.py for the corrected evaluation.

Usage (needs requirements-notebooks.txt):
    python experiments/original_experiments.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.experimental_analysis import (
    find_pca_threshold, plot_pca_variance_comparison, pca_reduce,
    run_tsne, run_umap,
    plot_2d_scatter, plot_3d_interactive, plot_3d_static,
    train_and_evaluate, build_comparison_table,
    FEATURE_COLS, EXP_DIR, RANDOM_STATE,
)
from sklearn.preprocessing import LabelEncoder

# ── Load data ──────────────────────────────────────────────────────────────
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

embeddings = np.load("outputs/embeddings.npy")
metadata   = pd.read_csv("data/processed/embeddings_metadata.csv")
features   = pd.read_csv("data/processed/features_original.csv")

labels = metadata["quality_label"].values
print(f"  Embeddings: {embeddings.shape}")
print(f"  Metadata:   {metadata.shape}")
print(f"  Features:   {features.shape}")

# Encode labels once for classification
le = LabelEncoder()
y = le.fit_transform(labels)
print(f"  Classes:    {list(le.classes_)}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  EXPERIMENT 1 - PCA 90% Variance + t-SNE                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 70)
print("  EXPERIMENT 1 - PCA 90% Variance Threshold + t-SNE")
print("=" * 70)

# Step 1a: Find how many components for 90%
n_90, cumulative, pca_full = find_pca_threshold(embeddings, threshold=0.90)

# Step 1b: Plot variance comparison
plot_pca_variance_comparison(cumulative, n_90)

# Step 1c: Apply PCA with 90% variance
emb_pca138, pca_138 = pca_reduce(embeddings, n_components=n_90)

# Step 1d: Also get baseline PCA-50 for comparison
emb_pca50, pca_50 = pca_reduce(embeddings, n_components=50)

# Step 1e: Run t-SNE on BOTH PCA variants for 2D comparison
tsne_2d_from_pca50  = run_tsne(emb_pca50,  n_components=2)
tsne_2d_from_pca138 = run_tsne(emb_pca138, n_components=2)

# Step 1f: Plot both side by side
plot_2d_scatter(
    tsne_2d_from_pca50, labels,
    title=f"t-SNE 2D - from PCA-50 ({cumulative[49]*100:.1f}% variance)",
    save_path=os.path.join(EXP_DIR, "tsne_2d_pca50.png"),
)
plot_2d_scatter(
    tsne_2d_from_pca138, labels,
    title=f"t-SNE 2D - from PCA-{n_90} ({cumulative[n_90-1]*100:.1f}% variance)",
    save_path=os.path.join(EXP_DIR, f"tsne_2d_pca{n_90}.png"),
)

# Step 1g: Side-by-side comparison figure
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, coords, title_suffix in [
    (axes[0], tsne_2d_from_pca50,  f"PCA-50 → t-SNE 2D\n({cumulative[49]*100:.1f}% variance)"),
    (axes[1], tsne_2d_from_pca138, f"PCA-{n_90} → t-SNE 2D\n({cumulative[n_90-1]*100:.1f}% variance)"),
]:
    for lbl, color in [("correct","#4ade80"),("partial","#60a5fa"),("incorrect","#f87171"),("needs_review","#fbbf24")]:
        mask = labels == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1], c=color, label=lbl, s=10, alpha=0.6)
    ax.set_title(title_suffix, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)

plt.suptitle("Effect of PCA Variance Retention on t-SNE Visualization", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
comparison_path = os.path.join(EXP_DIR, "tsne_pca50_vs_pca138_comparison.png")
plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"✔ Saved side-by-side comparison → {comparison_path}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  EXPERIMENT 2 - 2D vs 3D Visualization                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 70)
print("  EXPERIMENT 2 - 2D vs 3D Visualization Comparison")
print("=" * 70)

# Use PCA-138 (90% variance) as the input for fair comparison
# 2D versions already computed above (tsne_2d_from_pca138)

# 3D t-SNE
tsne_3d = run_tsne(emb_pca138, n_components=3)
plot_3d_interactive(tsne_3d, labels,
                    title="t-SNE 3D - AI Response Quality (PCA-138, 90% variance)",
                    save_path=os.path.join(EXP_DIR, "tsne_3d_interactive.html"))
plot_3d_static(tsne_3d, labels,
               title="t-SNE 3D - AI Response Quality (PCA-138, 90% variance)",
               save_path=os.path.join(EXP_DIR, "tsne_3d_static.png"))

# 3D UMAP
umap_3d = run_umap(emb_pca138, n_components=3)
plot_3d_interactive(umap_3d, labels,
                    title="UMAP 3D - AI Response Quality (PCA-138, 90% variance)",
                    save_path=os.path.join(EXP_DIR, "umap_3d_interactive.html"))
plot_3d_static(umap_3d, labels,
               title="UMAP 3D - AI Response Quality (PCA-138, 90% variance)",
               save_path=os.path.join(EXP_DIR, "umap_3d_static.png"))

# Also generate 2D UMAP from PCA-138 for comparison
umap_2d = run_umap(emb_pca138, n_components=2)
plot_2d_scatter(umap_2d, labels,
                title=f"UMAP 2D - from PCA-{n_90} (90% variance)",
                save_path=os.path.join(EXP_DIR, f"umap_2d_pca{n_90}.png"))

# Side-by-side 2D vs 3D static comparison (t-SNE)
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
# 2D
for lbl, color in [("correct","#4ade80"),("partial","#60a5fa"),("incorrect","#f87171"),("needs_review","#fbbf24")]:
    mask = labels == lbl
    axes[0].scatter(tsne_2d_from_pca138[mask, 0], tsne_2d_from_pca138[mask, 1],
                    c=color, label=lbl, s=10, alpha=0.6)
axes[0].set_title("t-SNE 2D", fontsize=13, fontweight="bold")
axes[0].legend(fontsize=9)
axes[0].grid(True, linestyle="--", alpha=0.3)
# 3D (projected to first two axes for static view)
for lbl, color in [("correct","#4ade80"),("partial","#60a5fa"),("incorrect","#f87171"),("needs_review","#fbbf24")]:
    mask = labels == lbl
    axes[1].scatter(tsne_3d[mask, 0], tsne_3d[mask, 1],
                    c=color, label=lbl, s=10, alpha=0.6)
axes[1].set_title("t-SNE 3D (Axes 1-2 projection)", fontsize=13, fontweight="bold")
axes[1].legend(fontsize=9)
axes[1].grid(True, linestyle="--", alpha=0.3)

plt.suptitle("t-SNE: 2D vs 3D Comparison (from PCA-138)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
cmp2_path = os.path.join(EXP_DIR, "tsne_2d_vs_3d_comparison.png")
plt.savefig(cmp2_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"✔ Saved 2D vs 3D comparison → {cmp2_path}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  EXPERIMENT 3 - High-Dimensional Classification                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 70)
print("  EXPERIMENT 3 - Classification with More Dimensions")
print("=" * 70)

# Feature Set A: Baseline 16 features (for comparison)
X_baseline = features[FEATURE_COLS].values.astype(np.float32)

# Feature Set B: Raw 384-dim embeddings
X_emb384 = embeddings.astype(np.float32)

# Feature Set C: PCA-138 embeddings (90% variance)
X_pca138 = emb_pca138.astype(np.float32)

# Feature Set D: Combined (16 features + 384 embeddings = 400 dims)
X_combined = np.hstack([X_baseline, X_emb384]).astype(np.float32)

# Feature Set E: Combined (16 features + PCA-138 embeddings = 154 dims)
X_combined_pca = np.hstack([X_baseline, X_pca138]).astype(np.float32)

all_results = {}

print("\n── A: Baseline (16 hand-crafted features) ──")
all_results["A: Baseline (16 features)"] = train_and_evaluate(X_baseline, y, "Baseline (16 features)", le)

print("\n── B: Raw Embeddings (384 dims) ──")
all_results["B: Embeddings (384-dim)"] = train_and_evaluate(X_emb384, y, "Raw Embeddings (384-dim)", le)

print("\n── C: PCA-138 Embeddings (90% variance) ──")
all_results["C: PCA-138 (90% var)"] = train_and_evaluate(X_pca138, y, "PCA-138 Embeddings (90% var)", le)

print("\n── D: Combined (16 features + 384 embeddings = 400 dims) ──")
all_results["D: Combined (400-dim)"] = train_and_evaluate(X_combined, y, "Combined (16 + 384 = 400 dims)", le)

print("\n── E: Combined (16 features + PCA-138 = 154 dims) ──")
all_results["E: Combined (154-dim)"] = train_and_evaluate(X_combined_pca, y, "Combined (16 + PCA-138 = 154 dims)", le)


# ── Build and save comparison table ──────────────────────────────────────
comparison_df = build_comparison_table(all_results)

print("\n" + "=" * 70)
print("  FINAL COMPARISON TABLE")
print("=" * 70)
print(comparison_df.to_string(index=False))

# Save to CSV
table_path = os.path.join(EXP_DIR, "classification_comparison.csv")
os.makedirs(EXP_DIR, exist_ok=True)
comparison_df.to_csv(table_path, index=False)
print(f"\n✔ Saved comparison table → {table_path}")

# Save a nicely formatted text summary too
summary_path = os.path.join(EXP_DIR, "experiment_summary.txt")
with open(summary_path, "w") as f:
    f.write("EXPERIMENTAL RESULTS SUMMARY\n")
    f.write("=" * 70 + "\n\n")

    f.write("EXPERIMENT 1 - PCA Variance Analysis\n")
    f.write("-" * 40 + "\n")
    f.write(f"  Components for 90% variance: {n_90}\n")
    f.write(f"  Variance with 50 components (baseline): {cumulative[49]*100:.2f}%\n")
    f.write(f"  Variance with {n_90} components (new):    {cumulative[n_90-1]*100:.2f}%\n\n")

    f.write("EXPERIMENT 3 - Classification Comparison\n")
    f.write("-" * 40 + "\n")
    f.write(comparison_df.to_string(index=False))
    f.write("\n\n")

    # Find best overall
    best_row = comparison_df.loc[comparison_df["Test F1"].astype(float).idxmax()]
    f.write(f"BEST RESULT: {best_row['Feature Set']} / {best_row['Model']}\n")
    f.write(f"  Test F1: {best_row['Test F1']}  |  AUC: {best_row['AUC']}\n")

print(f"✔ Saved summary → {summary_path}")


# ── Final Output List ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  ALL GENERATED FILES")
print("=" * 70)
for fname in sorted(os.listdir(EXP_DIR)):
    fpath = os.path.join(EXP_DIR, fname)
    size = os.path.getsize(fpath)
    print(f"  {fname:45s}  {size:>10,} bytes")

print("\n✔ All experiments completed successfully!")
