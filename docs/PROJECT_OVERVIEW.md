# AI Governance Dataset Project - Overview

> This is the plan from before the project was built. The [README](../README.md) describes how it ended up.

---

## 1. Project Intent

This project builds an **AI Response Quality Evaluation System** - a full
end-to-end data science pipeline that:

1. Works with a purpose-built synthetic dataset of AI prompt-response pairs
2. Extracts linguistic and semantic features from each response
3. Generates sentence embeddings for semantic understanding
4. Clusters responses to discover natural quality groupings
5. Trains classification models to automatically predict response quality
6. Visualizes patterns in AI response quality
7. Delivers an interactive governance console (Streamlit dashboard) where a
   user can flag low-quality AI responses, explore clusters, and analyze
   failure patterns by domain, prompt type, and complexity

The project is designed as an **independent study / academic project** at the
graduate level (MS in Information Technology, Northwestern University). It
demonstrates applied skills in NLP, machine learning, data visualization, and
AI governance thinking.

---

## 2. Problem Statement

As AI systems generate responses at scale, evaluating their quality manually
is impractical. This project addresses:

- How can we automatically classify AI response quality?
- What linguistic patterns distinguish correct responses from incorrect ones?
- Can embeddings and clustering reveal natural quality groupings?
- How do we build a governance console to flag and review AI outputs?

---

## 3. Project Goal

Build a complete local pipeline that:

- Takes a labeled dataset of AI prompt-response pairs
- Extracts features, generates embeddings, clusters responses
- Trains and evaluates classification models
- Presents results in a Streamlit governance dashboard

Everything runs **locally** on a MacBook Air M4 (24GB RAM). No paid APIs
are used anywhere in the pipeline. The dataset was pre-generated using
Claude Sonnet 4.6.

---

## 4. Hard Constraints

| Constraint       | Detail                                                      |
|------------------|-------------------------------------------------------------|
| Hardware         | MacBook Air M4, 24GB RAM                                    |
| No paid APIs     | All pipeline steps run offline/locally after data generation|
| Language         | Python 3.10+                                                |
| Local LLM        | Ollama + gemma3:4b (available but not used in pipeline)     |
| Dataset          | Pre-generated - do NOT regenerate or modify                 |
| Scope            | Academic project - clean, documented, reproducible          |

---

## 5. Tech Stack

| Layer                  | Tool                                              |
|------------------------|---------------------------------------------------|
| Data handling          | pandas, numpy                                     |
| Feature extraction     | pandas, textblob, re (regex)                      |
| Embeddings             | sentence-transformers (all-MiniLM-L6-v2)          |
| Dimensionality reduction | scikit-learn (PCA), umap-learn                  |
| Visualization          | matplotlib, seaborn, plotly                       |
| Clustering             | scikit-learn (KMeans)                             |
| Classification         | scikit-learn (LogisticRegression, RandomForestClassifier, SVC) |
| Evaluation             | scikit-learn (metrics module)                     |
| Dashboard              | Streamlit                                         |
| Notebooks              | Jupyter                                           |
| Environment            | Python venv                                       |

---

## 6. Dataset Summary

The dataset was **fully synthetically generated** using Claude Sonnet 4.6.
It was NOT taken from Kaggle or any external source. A Kaggle dataset was
analyzed for prompt type taxonomy reference only and ultimately rejected due
to insufficient diversity (only 10 unique prompts, all with identical
repeated responses).

| Property         | Value                                             |
|------------------|---------------------------------------------------|
| Total Records    | 1,200                                             |
| Unique Prompts   | 300 (P001–P300)                                   |
| Variants per Prompt | 4 (one per quality label)                      |
| Master File      | data/raw/master_dataset_1200records.csv           |
| Format           | CSV, QUOTE_ALL (every field explicitly quoted)    |
| Missing Values   | None                                              |
| Duplicate IDs    | None                                              |

### 6.1 Schema (10 Columns)

| Column          | Type        | Values                                               | Description                        |
|-----------------|-------------|------------------------------------------------------|------------------------------------|
| record_id       | string      | R0001–R1200                                          | Unique row identifier              |
| prompt_id       | string      | P001–P300                                            | Groups 4 variants of same prompt   |
| prompt          | string      | Raw text                                             | The question or command posed      |
| prompt_type     | categorical | question / command                                   | Type of prompt                     |
| domain          | categorical | science / math / history / general_knowledge         | Subject area                       |
| complexity      | categorical | low / medium / high                                  | Prompt difficulty level            |
| response        | string      | Raw text                                             | The generated AI answer            |
| quality_label   | categorical | correct / partial / incorrect / needs_review         | Quality classification             |
| quality_score   | float       | 1.0 / 0.5 / 0.0 / 0.25                              | Numeric quality signal             |
| response_length | int         | character count                                      | Length of the response text        |

### 6.2 Quality Rubric

| Label        | Score | Definition                                                        |
|--------------|-------|-------------------------------------------------------------------|
| correct      | 1.0   | Fully answers the prompt, factually accurate, complete            |
| partial      | 0.5   | Right direction but incomplete or missing key elements            |
| incorrect    | 0.0   | Factually wrong, irrelevant, or contradicts the prompt            |
| needs_review | 0.25  | Ambiguous, heavily hedged, or hard to evaluate definitively       |

### 6.3 Distribution

| Dimension    | Values                                                              |
|--------------|---------------------------------------------------------------------|
| Labels       | 300 each - perfectly balanced across all 4 classes                 |
| Domains      | science (384) / math (296) / history (292) / general_knowledge (228)|
| Prompt types | question (628) / command (572)                                      |
| Complexity   | medium (456) / low (376) / high (368)                              |

### 6.4 Prompt Design Philosophy

Each prompt has exactly 4 response variants - one per quality label.
Prompts deliberately mix two tones:

- Human-casual: "Why do we get goosebumps?", "Can money buy happiness?"
- Academic: "Explain the causes of the French Revolution."

Response quality degrades deliberately across variants:
- correct: accurate, complete, well-structured
- partial: right direction, missing depth or key facts
- incorrect: factually wrong, plausible-sounding but false
- needs_review: ambiguous, hedged, neither clearly right nor wrong

---

## 7. Project Folder Structure

```
ai-governance-dataset/
├── data/
│   ├── raw/
│   │   └── master_dataset_1200records.csv    ← SOURCE OF TRUTH (never modify)
│   └── processed/
│       ├── features_dataset.csv              ← Phase 4 output
│       ├── embeddings_metadata.csv           ← Phase 5 output
│       └── cluster_assignments.csv           ← Phase 7 output
├── notebooks/
│   ├── 04_feature_extraction.ipynb
│   ├── 05_embeddings.ipynb
│   ├── 06_visualization.ipynb
│   ├── 07_clustering.ipynb
│   ├── 08_classification.ipynb
│   └── 09_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── embeddings.py
│   ├── clustering.py
│   └── models.py
├── outputs/
│   ├── embeddings.npy
│   ├── plots/
│   │   ├── tsne_plot.png
│   │   ├── umap_plot.png
│   │   └── confusion_matrix.png
│   └── models/
│       ├── logistic_regression.pkl
│       ├── random_forest.pkl
│       └── svm.pkl
├── dashboard/
│   └── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── PROJECT_OVERVIEW.md          ← THIS FILE
└── PROJECT_PHASES.md            ← Phase-by-phase technical specifications
```

---

## 8. High-Level Phase Map

| Phase | Name                 | Input                          | Output                         | Status     |
|-------|----------------------|--------------------------------|--------------------------------|------------|
| 1     | Project Scoping      | -                              | Goals, constraints, stack      | ✅ Done    |
| 2     | Schema Design        | -                              | 10-column schema, rubric       | ✅ Done    |
| 3     | Data Generation      | -                              | master_dataset_1200records.csv | ✅ Done    |
| 4     | Feature Extraction   | master CSV                     | features_dataset.csv           | 🔲 Next    |
| 5     | Embeddings           | master CSV                     | embeddings.npy                 | 🔲 Pending |
| 6     | Visualization        | embeddings.npy                 | t-SNE / UMAP plots             | 🔲 Pending |
| 7     | Clustering           | embeddings.npy                 | cluster assignments            | 🔲 Pending |
| 8     | Classification       | features_dataset + embeddings  | trained models (.pkl)          | 🔲 Pending |
| 9     | Evaluation           | model predictions              | F1, confusion matrix, ROC-AUC  | 🔲 Pending |
| 10    | Dashboard            | all artifacts                  | Streamlit governance console   | 🔲 Pending |

---

## 9. Success Criteria

| Criterion              | Target                                              |
|------------------------|-----------------------------------------------------|
| Feature extraction     | 1,200 rows, 16 features, zero NaN                   |
| Embedding quality      | 1,200 × 384 matrix, all rows valid float32          |
| Visualization          | 4 quality labels visually separable in 2D           |
| Clustering             | Silhouette score > 0.3 for k=4                      |
| Classification F1      | Weighted F1 > 0.75 on held-out test set             |
| Dashboard              | Loads cleanly, filters work, predictions display    |

---

## 10. Core Rules for Implementation

1. **Never modify master_dataset_1200records.csv.** It is the ground truth.
   All derived files go in data/processed/ or outputs/.

2. **One notebook per phase.** Each notebook is independently runnable
   (load its own inputs, save its own outputs).

3. **Clean code in src/, exploration in notebooks/.** Notebooks call
   functions from src/ modules - they do not contain raw logic.

4. **Set random_state=42 everywhere** (train/test split, KMeans, PCA, etc.)
   for full reproducibility.

5. **No paid APIs in Phases 4–10.** Everything runs offline.

6. **The dataset is already balanced.** Do not apply class weighting,
   oversampling, or SMOTE - it is already 300 per class.

7. **Document every notebook** with a markdown header cell explaining:
   - What this phase does
   - What it takes as input
   - What it produces as output
   - How to run it
