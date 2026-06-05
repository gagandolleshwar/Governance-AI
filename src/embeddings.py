"""
Phase 5 — Embedding Generation Module
=======================================

Converts each prompt-response pair into a dense 384-dimensional semantic
vector using the pre-trained all-MiniLM-L6-v2 sentence transformer model.

The input text is constructed as:
    f"{prompt} [SEP] {response}"

Embeddings are encoded in batches of 64 for memory efficiency.

Input:
    data/raw/master_dataset_1200records.csv
    data/processed/features_dataset.csv  (for record_id alignment check)

Output:
    outputs/embeddings.npy               shape (1200, 384), dtype float32
    data/processed/embeddings_metadata.csv  columns: record_id, prompt_id,
                                            quality_label, quality_score
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ── Constants ────────────────────────────────────────────────────────────────

MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
BATCH_SIZE: int = 64


# ═══════════════════════════════════════════════════════════════════════════
# Text Construction
# ═══════════════════════════════════════════════════════════════════════════

def build_texts(df: pd.DataFrame) -> list:
    """Concatenate prompt and response into a single string per row.

    Format: "{prompt} [SEP] {response}"

    Args:
        df: DataFrame containing 'prompt' and 'response' columns.

    Returns:
        List of strings, one per row, in original row order.
    """
    if "prompt" not in df.columns or "response" not in df.columns:
        raise ValueError("DataFrame must contain 'prompt' and 'response' columns.")

    texts = [
        f"{str(row['prompt'])} [SEP] {str(row['response'])}"
        for _, row in df.iterrows()
    ]
    return texts


# ═══════════════════════════════════════════════════════════════════════════
# Embedding Generation
# ═══════════════════════════════════════════════════════════════════════════

def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the sentence transformer model.

    Downloads the model on first use (~80MB); cached locally thereafter.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        Loaded SentenceTransformer model.
    """
    print(f"▸ Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"✔ Model loaded — embedding dimension: {EMBEDDING_DIM}")
    return model


def generate_embeddings(
    df: pd.DataFrame,
    model: Optional[SentenceTransformer] = None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Generate 384-dimensional embeddings for each prompt-response pair.

    Args:
        df:         DataFrame with 'prompt' and 'response' columns.
        model:      Pre-loaded SentenceTransformer. If None, loads automatically.
        batch_size: Number of texts to encode per batch (default 64).

    Returns:
        numpy array of shape (len(df), 384), dtype float32.

    Raises:
        ValueError: If required columns are missing or output shape is wrong.
    """
    if model is None:
        model = load_model()

    texts = build_texts(df)
    print(f"▸ Encoding {len(texts)} texts in batches of {batch_size} …")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # Ensure float32 dtype as specified
    embeddings = embeddings.astype(np.float32)

    print(f"✔ Embeddings generated — shape: {embeddings.shape}, dtype: {embeddings.dtype}")
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════
# Metadata Construction
# ═══════════════════════════════════════════════════════════════════════════

def build_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the four identifier columns as the metadata DataFrame.

    Row index in metadata_df corresponds exactly to row index in embeddings.npy.

    Args:
        df: Raw master DataFrame (1200 rows).

    Returns:
        DataFrame with columns: record_id, prompt_id, quality_label, quality_score.
    """
    required = {"record_id", "prompt_id", "quality_label", "quality_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for metadata: {missing}")

    return df[["record_id", "prompt_id", "quality_label", "quality_score"]].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def validate_embeddings(embeddings: np.ndarray, metadata_df: pd.DataFrame) -> None:
    """Run the full validation checklist from PROJECT_PHASES.md.

    Args:
        embeddings:  numpy array of shape (1200, 384).
        metadata_df: DataFrame with 1200 rows.

    Raises:
        AssertionError with descriptive message on failure.
    """
    print("\n▸ Running embedding validation checklist …")

    assert embeddings.shape == (1200, EMBEDDING_DIM), \
        f"Shape mismatch: expected (1200, {EMBEDDING_DIM}), got {embeddings.shape}"

    assert embeddings.dtype == np.float32, \
        f"Dtype should be float32, got {embeddings.dtype}"

    assert not np.isnan(embeddings).any(), \
        f"NaN values found in embeddings — count: {np.isnan(embeddings).sum()}"

    assert not np.isinf(embeddings).any(), \
        f"Inf values found in embeddings — count: {np.isinf(embeddings).sum()}"

    assert len(metadata_df) == 1200, \
        f"Metadata row count mismatch: expected 1200, got {len(metadata_df)}"

    # Verify metadata has no NaN
    assert metadata_df.isnull().sum().sum() == 0, \
        "NaN values found in metadata DataFrame"

    print("✔ All embedding validation checks passed!")


# ═══════════════════════════════════════════════════════════════════════════
# Save Outputs
# ═══════════════════════════════════════════════════════════════════════════

def save_outputs(
    embeddings: np.ndarray,
    metadata_df: pd.DataFrame,
    embeddings_path: str = "outputs/embeddings.npy",
    metadata_path: str = "data/processed/embeddings_metadata.csv",
) -> None:
    """Persist embeddings and metadata to disk.

    Args:
        embeddings:      numpy array (1200, 384).
        metadata_df:     DataFrame (1200 rows × 4 cols).
        embeddings_path: Destination for .npy file.
        metadata_path:   Destination for metadata CSV.
    """
    os.makedirs(os.path.dirname(embeddings_path), exist_ok=True)
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)

    np.save(embeddings_path, embeddings)
    print(f"✔ Saved embeddings  → {embeddings_path}  {embeddings.shape}")

    metadata_df.to_csv(metadata_path, index=False)
    print(f"✔ Saved metadata    → {metadata_path}  {metadata_df.shape}")


# ═══════════════════════════════════════════════════════════════════════════
# High-level Pipeline Function
# ═══════════════════════════════════════════════════════════════════════════

def run_embedding_pipeline(
    raw_csv_path: str = "data/raw/master_dataset_1200records.csv",
    features_csv_path: str = "data/processed/features_dataset.csv",
    embeddings_path: str = "outputs/embeddings.npy",
    metadata_path: str = "data/processed/embeddings_metadata.csv",
) -> tuple:
    """End-to-end embedding pipeline: load → build texts → encode → validate → save.

    Args:
        raw_csv_path:      Path to master dataset CSV.
        features_csv_path: Path to features dataset CSV (for alignment check).
        embeddings_path:   Output path for .npy file.
        metadata_path:     Output path for metadata CSV.

    Returns:
        Tuple of (embeddings: np.ndarray, metadata_df: pd.DataFrame).
    """
    # 1. Load raw data
    print(f"▸ Loading raw data from {raw_csv_path}")
    df_raw = pd.read_csv(raw_csv_path)
    print(f"  Shape: {df_raw.shape}")
    assert len(df_raw) == 1200, f"Expected 1200 rows in raw CSV, got {len(df_raw)}"

    # 2. Load features (alignment check — must be same row order)
    print(f"▸ Loading features from {features_csv_path}")
    df_features = pd.read_csv(features_csv_path)
    assert len(df_features) == 1200, f"Expected 1200 rows in features CSV, got {len(df_features)}"
    assert (df_raw["record_id"].values == df_features["record_id"].values).all(), \
        "record_id order mismatch between raw CSV and features CSV"
    print("  ✔ record_id alignment confirmed")

    # 3. Load model
    model = load_model()

    # 4. Generate embeddings
    embeddings = generate_embeddings(df_raw, model=model)

    # 5. Build metadata
    metadata_df = build_metadata(df_raw)

    # 6. Validate
    validate_embeddings(embeddings, metadata_df)

    # 7. Save
    save_outputs(embeddings, metadata_df, embeddings_path, metadata_path)

    return embeddings, metadata_df
