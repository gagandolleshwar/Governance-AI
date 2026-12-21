# Progress

> This is my working log from the first version. The evaluation was corrected later:
> prompts are now kept together, and word matching was fixed. The current numbers are
> in the [README](../README.md).

## Completed Phases
- [x] Phase 1: Project Scoping
- [x] Phase 2: Schema Design  
- [x] Phase 3: Data Generation (master_dataset_1200records.csv ready)
- [x] Phase 4: Feature Extraction (16 features, 1200 rows × 20 cols, zero NaN)

## In Progress / Todo
- [x] Phase 5: Embeddings (outputs/embeddings.npy (1200, 384) + embeddings_metadata.csv)
- [x] Phase 6: Visualization (tsne_plot.png, umap_plot.png, pca_scree.png, embeddings_2d.csv, pca50.npy)
- [x] Phase 7: Clustering (cluster_assignments.csv, elbow_plot.png, cluster overlays)
- [x] Phase 8: Classification (LR/RF/SVM trained, Test F1=0.6217 SVM best, AUC=0.84+)
- [x] Phase 9: Evaluation (confusion matrices, ROC curves, error analysis - 5 plots)
- [x] Phase 10: Dashboard (streamlit run dashboard/app.py - 5 sections, fully interactive)
- [x] Experiments (Professor's suggestions: 90% PCA variance, 3D embeddings, high-dimensional classification)

## Files Generated So Far
- data/raw/master_dataset_1200records.csv ✅
- src/features.py ✅ (16 feature functions with docstrings + type hints)
- notebooks/04_feature_extraction.ipynb ✅ (loads data, extracts features, validates, saves)
- data/processed/features_dataset.csv ✅ (1200 rows × 20 columns, zero NaN)
- src/embeddings.py ✅ (generate_embeddings, validate, save functions)
- notebooks/05_embeddings.ipynb ✅ (loads data, encodes, validates, saves + statistics)
- notebooks/06_visualization.ipynb ✅ (PCA scree, t-SNE plot, UMAP plot, 2D coords, PCA-50 array)
- src/clustering.py ✅ (run_kmeans, elbow_analysis, plot_elbow, cluster_label_alignment)
- notebooks/07_clustering.ipynb ✅ (elbow k=2-10, cluster assignments, overlay plots, side-by-side comparison)
- src/models.py ✅ (load_features, prepare_splits, scale, train, cv, evaluate, save functions)
- notebooks/08_classification.ipynb ✅ (train LR/RF/SVM, CV, confusion matrices, feature importance, pkl save)
- src/evaluation.py ✅ (load_all_models, compute_all_metrics, plot_roc_curves, error_analysis)
- notebooks/09_evaluation.ipynb ✅ (classification reports, ROC curves, error analysis by domain/complexity)
- dashboard/app.py ✅ (5-section Streamlit governance console - overview, explorer, flagged, clusters, failure)
- src/experimental_analysis.py ✅ (Experiment runner helpers and logic)
- experiments/original_experiments.py ✅ (Master experimental script)
- outputs/experimental/ ✅ (12 generated plot, HTML, and CSV outputs, rebuilt by the script)

## Experimental Analysis (Professor Suggestions)
In response to the professor's feedback, three separate experiments were conducted:

### 1. PCA Variance & t-SNE (90% target)
- **Question**: "Try for ~90% variance, how many factors? Then try to do t-SNE."
- **Finding**: **138 components** are needed to retain 90.05% variance (compared to 50 components retaining 61.31% in baseline). 
- **t-SNE Behavior**: The 2D t-SNE plot on PCA-138 is structurally very similar to PCA-50; the 4 quality label classes still overlap, proving that increasing PCA dimensions does not separate quality levels.

### 2. 2D vs 3D Embeddings Visualization
- **Question**: "Try embeddings in 2D and 3D and the difference."
- **Finding**: Static (PNG) and interactive (rotatable HTML) 3D t-SNE & UMAP plots show that adding a third spatial dimension does not resolve the overlap among quality classes. Responses cluster strongly by topic/domain, not by quality.

### 3. High-Dimensional Classification
- **Question**: "Also try more dimensions classification skipping visualization."
- **Finding**: 
  - **Embeddings Alone Perform Poorly**: Using raw 384-dimensional embeddings (best F1 = 0.5252 with LR) or PCA-138 (best F1 = 0.3328 with LR) results in much lower performance than the baseline 16 features (best F1 = 0.6217 with SVM).
  - **Marginal Combined Improvement**: Combining baseline features with raw embeddings (400 dimensions) yields the highest overall Test F1 of **0.6446** using Logistic Regression (a small improvement over baseline SVM).
  - **Curse of Dimensionality**: Random Forest and SVM models degrade significantly under high-dimensional feature spaces (e.g., 384 and 400 dimensions) due to sample sparsity (1200 records).

### Classification Experiment Summary Table
| Feature Set | Model | CV F1 | Test F1 | AUC |
|:---|:---|:---:|:---:|:---:|
| **Baseline (16 features)** | SVM (RBF) | 0.6747 | 0.6217 | 0.8403 |
| Embeddings (384-dim) | Logistic Regression | 0.5088 | 0.5252 | 0.7547 |
| PCA-138 (90% var) | Logistic Regression | 0.3436 | 0.3328 | 0.5881 |
| **Combined (400-dim)** | **Logistic Regression** | **0.6110** | **0.6446** | **0.8422** |
| Combined (154-dim) | Logistic Regression | 0.6124 | 0.5846 | 0.8277 |

*Note: All experimental code is fully self-contained to preserve baseline code/notebook outputs.*

## Known Issues / Notes
- Phase 4 top feature correlations with quality_score: word_count (+0.65), response_length (+0.65), length_ratio (+0.50)
- Domain and complexity features have zero correlation with quality_score (expected - dataset is balanced across these)
- Flesch Reading Ease uses a vowel-group syllable heuristic (no nltk dependency needed)
