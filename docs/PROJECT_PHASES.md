# AI Governance Dataset Project - Phase Specifications

> This is the plan from before the project was built. The [README](../README.md) describes how it ended up.

> Read PROJECT_OVERVIEW.md first for project goals, dataset schema, and constraints.
> This file contains detailed technical specifications for every phase.

---

## PHASE 4 - Feature Extraction

### Objective
Convert raw text columns (prompt, response) and categorical columns (domain,
complexity) into 16 numerical features suitable for machine learning.

### Input
- File: `data/raw/master_dataset_1200records.csv`
- Rows: 1,200
- Columns used: record_id, prompt_id, prompt, response, domain, complexity,
  quality_label, quality_score, response_length

### Output
- File: `data/processed/features_dataset.csv`
- Rows: 1,200
- Columns: record_id, prompt_id, quality_label, quality_score + 16 feature columns
- Total columns: 20
- No missing values allowed

### Deliverables
- `src/features.py` - All feature extraction functions (importable module)
- `notebooks/04_feature_extraction.ipynb` - Runs extraction, validates output,
  prints summary statistics

### The 16 Features

#### Group A: Text Length Features

**1. response_length** (int)
- Definition: Character count of the response string
- Note: Already present in master CSV - validate it matches re-computation
- Validation: `df['response'].str.len() == df['response_length']` must be True for all rows

**2. prompt_length** (int)
- Definition: Character count of the prompt string
- Computation: `df['prompt'].str.len()`

**3. length_ratio** (float)
- Definition: How verbose the response is relative to the prompt
- Formula: `response_length / (prompt_length + 1e-6)`
- Purpose: Longer responses to short prompts may indicate over-explanation
- Edge case: Add 1e-6 to denominator to prevent division by zero

**4. word_count** (int)
- Definition: Number of words in the response
- Computation: `len(response.split())`
- Note: Split on whitespace, do not strip punctuation

#### Group B: Semantic Relevance Features

**5. keyword_overlap_ratio** (float, range 0.0–1.0)
- Definition: Proportion of prompt words that also appear in the response
- Algorithm:
  ```
  prompt_words  = set(prompt.lower().split())
  response_words = set(response.lower().split())
  overlap = len(prompt_words & response_words)
  ratio   = overlap / (len(prompt_words) + 1e-6)
  ```
- Purpose: Measures whether the response addresses the prompt directly
- Note: No stopword removal - intentional, keeps computation simple and fast

#### Group C: Linguistic Style Features

**6. hedge_word_count** (int)
- Definition: Count of uncertainty/hedging words in the response
- Word list: ["might", "may", "could", "perhaps", "somewhat", "arguably",
              "likely", "seems", "tends", "generally", "often", "usually",
              "possibly", "presumably", "apparently"]
- Computation: Case-insensitive substring match against response words
- Purpose: needs_review responses tend to hedge more than correct responses

**7. negation_count** (int)
- Definition: Count of negation words in the response
- Word list: ["not", "no", "never", "neither", "nor", "nothing", "nobody",
              "nowhere", "cannot", "can't", "don't", "doesn't", "didn't",
              "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't"]
- Computation: Case-insensitive match
- Purpose: incorrect responses sometimes use strong negations incorrectly

**8. contains_numeric** (int, 0 or 1)
- Definition: Boolean flag - does the response contain any digit?
- Regex: `bool(re.search(r'\d', response))`
- Cast to int (0 or 1) for ML compatibility
- Purpose: Specific factual responses often contain numbers (dates, percentages)

#### Group D: Readability

**9. flesch_reading_ease** (float, range 0–100)
- Definition: Flesch Reading Ease score
  - 0–30: Very difficult (academic)
  - 30–50: Difficult
  - 50–60: Fairly difficult
  - 60–70: Standard
  - 70–80: Fairly easy
  - 80–100: Easy
- Formula: `206.835 - 1.015 * (words/sentences) - 84.6 * (syllables/words)`
- Library: Use `textblob.TextBlob` for sentence/word/syllable counts
- Error handling:
  - If sentences == 0 or words == 0: return 50.0 (neutral default)
  - Clip output to range [0.0, 100.0]
- Purpose: Quality level may correlate with response accessibility

#### Group E: Domain One-Hot Encoding (4 columns)

**10. domain_science** (int, 0 or 1)
**11. domain_math** (int, 0 or 1)
**12. domain_history** (int, 0 or 1)
**13. domain_general_knowledge** (int, 0 or 1)

- Computation: `(df['domain'] == 'science').astype(int)` etc.
- Validation: Each row must sum to exactly 1 across all 4 domain columns

#### Group F: Complexity One-Hot Encoding (3 columns)

**14. complexity_low** (int, 0 or 1)
**15. complexity_medium** (int, 0 or 1)
**16. complexity_high** (int, 0 or 1)

- Computation: `(df['complexity'] == 'low').astype(int)` etc.
- Validation: Each row must sum to exactly 1 across all 3 complexity columns

### Validation Checklist (Run Before Saving)

```python
assert len(df_out) == 1200,                          "Row count mismatch"
assert df_out.isnull().sum().sum() == 0,             "NaN values found"
assert (df_out['response_length'] == df_out['response'].str.len()).all(), "Length mismatch"
assert df_out['length_ratio'].between(0, 1000).all(), "length_ratio out of range"
assert df_out['keyword_overlap_ratio'].between(0, 1).all(), "overlap ratio out of range"
assert df_out['flesch_reading_ease'].between(0, 100).all(), "flesch out of range"
assert df_out[['domain_science','domain_math','domain_history','domain_general_knowledge']].sum(axis=1).eq(1).all(), "domain encoding error"
assert df_out[['complexity_low','complexity_medium','complexity_high']].sum(axis=1).eq(1).all(), "complexity encoding error"
```

### Summary Statistics to Print
After saving, print:
- Shape of output (rows × cols)
- `.describe()` for all numeric features
- Distribution of quality_label
- Correlation of each feature with quality_score (sorted descending)

---

## PHASE 5 - Embedding Generation

### Objective
Convert each prompt-response pair into a dense 384-dimensional semantic
vector using a pre-trained sentence transformer model.

### Input
- `data/raw/master_dataset_1200records.csv` (for prompt + response text)
- `data/processed/features_dataset.csv` (for record_id alignment)

### Output
- `outputs/embeddings.npy` - numpy array of shape (1200, 384), dtype float32
- `data/processed/embeddings_metadata.csv` - record_id, prompt_id,
  quality_label, quality_score (row index maps to embeddings.npy row)

### Model
- **Model name:** `all-MiniLM-L6-v2`
- **Library:** `sentence_transformers.SentenceTransformer`
- **Embedding dimension:** 384
- **Why this model:** Fast, lightweight (80MB), runs well on MacBook M4,
  strong performance on semantic similarity tasks

### Input Text Construction
Concatenate prompt and response with a separator:
```python
text = f"{row['prompt']} [SEP] {row['response']}"
```
Encode in batches of 64 for memory efficiency:
```python
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
```

### Validation Checklist
```python
assert embeddings.shape == (1200, 384),          "Shape mismatch"
assert embeddings.dtype == np.float32,           "Dtype should be float32"
assert not np.isnan(embeddings).any(),           "NaN in embeddings"
assert not np.isinf(embeddings).any(),           "Inf in embeddings"
assert len(metadata_df) == 1200,                 "Metadata row count mismatch"
```

### Save Instructions
```python
np.save('outputs/embeddings.npy', embeddings)
metadata_df.to_csv('data/processed/embeddings_metadata.csv', index=False)
```

### Deliverables
- `src/embeddings.py` - `generate_embeddings(df)` function
- `notebooks/05_embeddings.ipynb` - Loads CSV, generates embeddings, validates,
  saves npy and metadata CSV

---

## PHASE 6 - Visualization

### Objective
Reduce 384-dimensional embeddings to 2D and visualize quality label
separation using t-SNE and UMAP.

### Input
- `outputs/embeddings.npy` - shape (1200, 384)
- `data/processed/embeddings_metadata.csv` - for color labels

### Output
- `outputs/plots/tsne_plot.png`
- `outputs/plots/umap_plot.png`
- (Optional) Interactive Plotly HTML versions saved alongside

### Dimensionality Reduction Pipeline

**Step 1: PCA (384 → 50 dimensions)**
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=50, random_state=42)
embeddings_pca = pca.fit_transform(embeddings)
# Print: explained variance ratio (should retain ~80–90% of variance)
```

**Step 2a: t-SNE (50 → 2 dimensions)**
```python
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000,
            random_state=42, verbose=1)
embeddings_2d_tsne = tsne.fit_transform(embeddings_pca)
```

**Step 2b: UMAP (50 → 2 dimensions)**
```python
import umap
reducer = umap.UMAP(n_components=2, n_neighbors=15,
                    min_dist=0.1, random_state=42)
embeddings_2d_umap = reducer.fit_transform(embeddings_pca)
```

### Plot Specifications
- **Color map:** 4 distinct colors, one per quality_label
  - correct → green
  - partial → blue
  - incorrect → red
  - needs_review → orange
- **Point size:** 10
- **Alpha:** 0.6 (slight transparency for overlap visibility)
- **Legend:** Display quality label names
- **Title:** "t-SNE Visualization of AI Response Quality" / "UMAP..."
- **Figure size:** (12, 8) inches
- **DPI:** 150 for high-quality PNG output

### What to Look For
- If correct and incorrect clusters are spatially separated → embeddings
  capture quality signal well
- If clusters overlap heavily → embeddings alone may not be sufficient;
  features from Phase 4 become more important for classification

### Deliverables
- `notebooks/06_visualization.ipynb`
- Both PNG plots saved to `outputs/plots/`
- Brief markdown interpretation cell in notebook explaining what the plot shows

---

## PHASE 7 - Clustering

### Objective
Apply K-Means clustering to embeddings to discover natural groupings and
compare discovered clusters to known quality labels.

### Input
- `outputs/embeddings.npy`
- `data/processed/embeddings_metadata.csv`
- (Optional) `embeddings_2d_tsne` from Phase 6 for visualization overlay

### Output
- `data/processed/cluster_assignments.csv`
  - Columns: record_id, prompt_id, quality_label, quality_score, cluster_id

### Clustering Approach

**Step 1: Baseline - k=4 (matching number of quality classes)**
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(embeddings_pca)
sil_score = silhouette_score(embeddings_pca, cluster_labels)
print(f"Silhouette score (k=4): {sil_score:.4f}")
```

**Step 2: Elbow analysis - try k from 2 to 10**
```python
inertias = []
silhouette_scores = []
k_values = range(2, 11)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings_pca)
    inertias.append(km.inertia_)
    silhouette_scores.append(silhouette_score(embeddings_pca, labels))

# Plot: inertia (elbow) and silhouette score vs k
```

**Step 3: Cluster-to-label alignment**
Cross-tabulate discovered cluster_id with quality_label to see alignment:
```python
pd.crosstab(df['cluster_id'], df['quality_label'])
```

**Step 4: Best k selection**
Use the k with the highest silhouette score. If k=4 has a good score,
keep it. Otherwise use the best k found and note the discrepancy.

### Validation Checklist
```python
assert 'cluster_id' in df.columns
assert df['cluster_id'].nunique() >= 2
assert len(df) == 1200
```

### Deliverables
- `src/clustering.py` - `run_kmeans(embeddings, k)` and
  `elbow_analysis(embeddings, k_range)` functions
- `notebooks/07_clustering.ipynb`
- Saved `data/processed/cluster_assignments.csv`
- Elbow plot saved to `outputs/plots/elbow_plot.png`

---

## PHASE 8 - Classification

### Objective
Train supervised classification models to predict `quality_label` from
features extracted in Phase 4 (and optionally combined with embeddings).

### Input
- `data/processed/features_dataset.csv` - 16 features
- (Optional) `outputs/embeddings.npy` - for embedding-augmented models

### Output
- Trained model files: `outputs/models/logistic_regression.pkl`,
  `random_forest.pkl`, `svm.pkl`

### Feature Sets

**Feature Set A - Text features only (16 columns)**
Use all 16 features from features_dataset.csv.

**Feature Set B - Embeddings only (384 columns)**
Use embeddings.npy directly as feature matrix.

**Feature Set C - Combined (400 columns)**
Concatenate Feature Set A + Feature Set B.
Start with Feature Set A. If time permits, try B and C.

### Target Variable
- Column: `quality_label`
- Classes: correct, partial, incorrect, needs_review (4 classes)
- Encoding: Use `LabelEncoder` or `OrdinalEncoder`

### Train / Test Split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # IMPORTANT: maintain class balance in split
)
# Train: 960 samples (240 per class)
# Test:  240 samples (60 per class)
```

### Models to Train

**Model 1: Logistic Regression**
```python
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
```

**Model 2: Random Forest**
```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)   # No scaling needed
```

**Model 3: Support Vector Machine**
```python
from sklearn.svm import SVC
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
```

### Scaling
Apply `StandardScaler` before Logistic Regression and SVM.
Random Forest does not require scaling.
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)   # fit on train only
```

### Cross-Validation (Before Final Evaluation)
```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X_train, y_train, cv=5,
                         scoring='f1_weighted')
print(f"CV F1: {scores.mean():.4f} ± {scores.std():.4f}")
```

### Saving Models
```python
import pickle
with open('outputs/models/logistic_regression.pkl', 'wb') as f:
    pickle.dump({'model': lr, 'scaler': scaler}, f)
# Repeat for RF (no scaler needed) and SVM
```

### Deliverables
- `src/models.py` - Training, scaling, saving functions
- `notebooks/08_classification.ipynb`
- All 3 model pkl files saved to `outputs/models/`

---

## PHASE 9 - Evaluation

### Objective
Comprehensively evaluate all three trained models and produce the metrics
and visualizations needed for academic reporting.

### Input
- `outputs/models/logistic_regression.pkl`
- `outputs/models/random_forest.pkl`
- `outputs/models/svm.pkl`
- Test set (X_test, y_test) reconstructed from features_dataset.csv
  using the same random_state=42 split

### Metrics to Compute (Per Model)

**1. Classification Report**
```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred,
      target_names=['correct','incorrect','needs_review','partial']))
```
Includes: precision, recall, F1 per class + weighted average

**2. Weighted F1 Score**
```python
from sklearn.metrics import f1_score
f1 = f1_score(y_test, y_pred, average='weighted')
```

**3. Confusion Matrix**
```python
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
    display_labels=['correct','incorrect','needs_review','partial'])
plt.savefig('outputs/plots/confusion_matrix_lr.png', dpi=150)
```

**4. ROC-AUC (One-vs-Rest)**
```python
from sklearn.metrics import roc_auc_score
# Use predict_proba for each model
auc = roc_auc_score(y_test_bin, y_proba,
                    multi_class='ovr', average='weighted')
```

**5. Feature Importance (Random Forest only)**
```python
importances = pd.Series(rf.feature_importances_,
                         index=feature_names).sort_values(ascending=False)
# Bar chart saved to outputs/plots/feature_importance.png
```

### Comparison Table
Print a summary table comparing all 3 models:
```
| Model               | CV F1  | Test F1 | AUC   |
|---------------------|--------|---------|-------|
| Logistic Regression | 0.xx   | 0.xx    | 0.xx  |
| Random Forest       | 0.xx   | 0.xx    | 0.xx  |
| SVM                 | 0.xx   | 0.xx    | 0.xx  |
```

### Error Analysis
After identifying the best model:
- Which quality_label is predicted worst? (Lowest per-class F1)
- Which domain has the most misclassifications?
- Which complexity level is hardest to classify?
- Are there systematic confusions between partial and needs_review?

### Deliverables
- `notebooks/09_evaluation.ipynb`
- Saved plots: confusion matrix (×3), ROC curves, feature importance
- Final comparison table printed in notebook

---

## PHASE 10 - Streamlit Dashboard (Governance Console)

### Objective
Build an interactive local dashboard where users can:
1. Browse and filter the 1,200 response records
2. See quality predictions from the best model
3. Flag responses for human review
4. Explore quality clusters from Phase 7
5. Analyze failure patterns by domain, complexity, prompt_type

### Input
- `data/raw/master_dataset_1200records.csv`
- `data/processed/features_dataset.csv`
- `data/processed/cluster_assignments.csv`
- `outputs/models/` - best performing model pkl
- `outputs/embeddings.npy` (for cluster display)

### File
- `dashboard/app.py`

### Dashboard Pages / Sections

**Section 1: Overview**
- KPI cards: Total records, % correct, % flagged, % needs_review
- Bar chart: Quality label distribution
- Bar chart: Domain distribution

**Section 2: Response Explorer**
- Sidebar filters: domain, complexity, prompt_type, quality_label
- Table display: filtered records with columns:
  record_id, prompt, response (truncated), quality_label, quality_score,
  predicted_label (from model), cluster_id
- Color-code rows: green=correct, blue=partial, red=incorrect, orange=needs_review

**Section 3: Flagged Responses**
- Filter to show only: incorrect + needs_review
- Sortable by quality_score (ascending = worst first)
- Export button: Download filtered table as CSV

**Section 4: Cluster Explorer**
- 2D scatter plot (use pre-computed t-SNE coordinates)
- Color by: quality_label or cluster_id (toggle)
- Hover tooltip: record_id, prompt snippet, quality_label

**Section 5: Failure Analysis**
- Heatmap: Misclassification rate by domain × complexity
- Bar chart: Top prompt_types with most incorrect responses
- Most common words in incorrect responses (simple word frequency)

### Run Instructions
```bash
cd ai-governance-dataset/
source venv/bin/activate
streamlit run dashboard/app.py
```

### Deliverables
- `dashboard/app.py` - complete Streamlit application
- All data loaded from local files (no API calls)
- Must run on MacBook Air M4 without errors

---

## DEPENDENCIES (requirements.txt)

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
textblob>=0.17.1
sentence-transformers>=2.2.2
umap-learn>=0.5.3
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.14.0
streamlit>=1.28.0
jupyter>=1.0.0
notebook>=7.0.0
ipykernel>=6.25.0
```

---

## SETUP INSTRUCTIONS

```bash
# 1. Navigate to project folder
cd ~/projects/ai-governance-dataset

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate          # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download TextBlob corpora (needed for Flesch score)
python -m textblob.download_corpora

# 5. Verify data file is in place
ls data/raw/master_dataset_1200records.csv

# 6. Launch Jupyter for notebooks
jupyter notebook

# 7. Run dashboard (after Phase 10)
streamlit run dashboard/app.py
```

---

## INSTRUCTIONS FOR AI CODING ASSISTANT

If you are an AI coding assistant reading this file:

1. Read PROJECT_OVERVIEW.md first to understand the project goals,
   dataset schema, quality rubric, and constraints.

2. This file (PROJECT_PHASES.md) contains the complete technical
   specification for every phase. Follow these specs exactly.

3. The master CSV (`data/raw/master_dataset_1200records.csv`) already
   exists on the user's laptop. Do NOT generate or mock data.

4. For each phase you implement:
   - Create the corresponding src/ module with clean, documented functions
   - Create the corresponding notebook that calls those functions
   - Follow the validation checklists exactly
   - Use random_state=42 everywhere for reproducibility

5. Do NOT deviate from the feature definitions, column names, file paths,
   or output formats specified here. Everything downstream depends on them.

6. If a specification is ambiguous, ask the user to clarify before
   proceeding. Do not make silent assumptions.

7. Write production-quality code:
   - Docstrings on every function
   - Error handling with informative messages
   - Comments explaining non-obvious logic
   - Type hints where helpful

8. Start with Phase 4 unless the user instructs otherwise.
