"""
Phase 8 — Classification Module
==================================

Trains three supervised classifiers to predict quality_label from the 16
hand-crafted features extracted in Phase 4.

Models:
    1. Logistic Regression  (requires StandardScaler)
    2. Random Forest        (no scaling needed)
    3. Support Vector Machine — RBF kernel (requires StandardScaler)

Target:  quality_label (4 classes: correct / partial / incorrect / needs_review)
Split:   80/20 stratified, random_state=42
CV:      5-fold, scoring='f1_weighted'

Input:   data/processed/features_dataset.csv
Output:  outputs/models/logistic_regression.pkl
         outputs/models/random_forest.pkl
         outputs/models/svm.pkl
"""

import os
import pickle
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    f1_score,
    confusion_matrix,
)

RANDOM_STATE: int = 42

# 16 feature columns (in order from Phase 4 output)
FEATURE_COLS: List[str] = [
    "response_length", "prompt_length", "length_ratio", "word_count",
    "keyword_overlap_ratio", "hedge_word_count", "negation_count",
    "contains_numeric", "flesch_reading_ease",
    "domain_science", "domain_math", "domain_history", "domain_general_knowledge",
    "complexity_low", "complexity_medium", "complexity_high",
]

TARGET_COL: str = "quality_label"

MODELS_DIR: str = "outputs/models"


# ═══════════════════════════════════════════════════════════════════════════
# Data Loading and Splitting
# ═══════════════════════════════════════════════════════════════════════════

def load_features(csv_path: str = "data/processed/features_dataset.csv") -> pd.DataFrame:
    """Load the Phase 4 features dataset.

    Args:
        csv_path: Path to features_dataset.csv.

    Returns:
        DataFrame with 1200 rows and 20 columns.

    Raises:
        ValueError: If required columns are missing.
    """
    df = pd.read_csv(csv_path)
    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in features CSV: {missing}")
    assert len(df) == 1200, f"Expected 1200 rows, got {len(df)}"
    assert df[FEATURE_COLS].isnull().sum().sum() == 0, "NaN in feature columns"
    return df


def prepare_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """Create stratified train/test split with encoded labels.

    Args:
        df:        Features DataFrame.
        test_size: Fraction for test set (default 0.2 → 240 samples).

    Returns:
        X_train, X_test, y_train, y_test, label_encoder
        Sizes: train=960 (240/class), test=240 (60/class)
    """
    X = df[FEATURE_COLS].values.astype(np.float32)
    y_raw = df[TARGET_COL].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"Classes: {list(le.classes_)}")
    return X_train, X_test, y_train, y_test, le


# ═══════════════════════════════════════════════════════════════════════════
# Scaling
# ═══════════════════════════════════════════════════════════════════════════

def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on training data; transform train and test.

    Scaler is fit on train only to prevent data leakage.

    Args:
        X_train: Training feature matrix.
        X_test:  Test feature matrix.

    Returns:
        X_train_scaled, X_test_scaled, fitted scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


# ═══════════════════════════════════════════════════════════════════════════
# Model Training
# ═══════════════════════════════════════════════════════════════════════════

def train_logistic_regression(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
) -> LogisticRegression:
    """Train Logistic Regression on scaled features.

    Args:
        X_train_scaled: Scaled training features.
        y_train:        Encoded class labels.

    Returns:
        Fitted LogisticRegression model.
    """
    print("  ▸ Training Logistic Regression …")
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_scaled, y_train)
    print("  ✔ Logistic Regression trained")
    return lr


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestClassifier:
    """Train Random Forest on raw (unscaled) features.

    Args:
        X_train: Unscaled training features.
        y_train: Encoded class labels.

    Returns:
        Fitted RandomForestClassifier model.
    """
    print("  ▸ Training Random Forest …")
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    print("  ✔ Random Forest trained")
    return rf


def train_svm(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
) -> SVC:
    """Train Support Vector Machine (RBF kernel) on scaled features.

    Args:
        X_train_scaled: Scaled training features.
        y_train:        Encoded class labels.

    Returns:
        Fitted SVC model (probability=True for ROC-AUC in Phase 9).
    """
    print("  ▸ Training Support Vector Machine (RBF) …")
    svm = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    svm.fit(X_train_scaled, y_train)
    print("  ✔ SVM trained")
    return svm


# ═══════════════════════════════════════════════════════════════════════════
# Cross-Validation
# ═══════════════════════════════════════════════════════════════════════════

def cross_validate_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv: int = 5,
    model_name: str = "",
) -> Tuple[float, float]:
    """Run k-fold cross-validation on the training set.

    Args:
        model:      Fitted or unfitted sklearn estimator.
        X_train:    Training feature matrix (scaled if required).
        y_train:    Training labels.
        cv:         Number of folds (default 5).
        model_name: Display name for logging.

    Returns:
        (mean_f1, std_f1)
    """
    scores = cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring="f1_weighted",
    )
    mean_f1, std_f1 = scores.mean(), scores.std()
    print(f"  {model_name:25s}  CV F1: {mean_f1:.4f} ± {std_f1:.4f}")
    return mean_f1, std_f1


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    model_name: str = "",
) -> Dict[str, Any]:
    """Evaluate a trained model on the held-out test set.

    Args:
        model:         Fitted sklearn estimator.
        X_test:        Test feature matrix (scaled if required).
        y_test:        True encoded class labels.
        label_encoder: Fitted LabelEncoder (for display names).
        model_name:    Display name for logging.

    Returns:
        Dict with keys: y_pred, f1, report, confusion_matrix
    """
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'─' * 50}")
    print(f"  {model_name} — Test F1 (weighted): {f1:.4f}")
    print(f"{'─' * 50}")
    print(report)

    return {
        "y_pred": y_pred,
        "f1": f1,
        "report": report,
        "confusion_matrix": cm,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Saving Models
# ═══════════════════════════════════════════════════════════════════════════

def save_model(
    payload: Dict[str, Any],
    filename: str,
    models_dir: str = MODELS_DIR,
) -> str:
    """Serialize model (and optional scaler) to a pickle file.

    Args:
        payload:    Dict containing 'model' key and optionally 'scaler',
                    'label_encoder', 'feature_cols'.
        filename:   e.g. 'logistic_regression.pkl'
        models_dir: Directory to save into.

    Returns:
        Full path to saved file.
    """
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, filename)
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"  ✔ Saved → {path}")
    return path


def load_model_pkl(path: str) -> Dict[str, Any]:
    """Load a pickled model payload from disk.

    Args:
        path: Full path to .pkl file.

    Returns:
        Dict with 'model' and optional 'scaler', 'label_encoder' keys.
    """
    with open(path, "rb") as f:
        return pickle.load(f)
