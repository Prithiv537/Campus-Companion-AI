"""
Campus Companion AI - Attendance Risk Predictor Training Pipeline

This script trains and evaluates three classification models to predict
student attendance risk level (Safe, Warning, Critical) using the
preprocessed campus activity dataset. The best-performing model is
automatically selected and saved for later use in the Streamlit
application.

Models trained:
    - Random Forest Classifier
    - Decision Tree Classifier
    - Logistic Regression

Outputs:
    - saved_models/attendance_model.pkl             (best trained model)
    - reports/attendance_classification_report.txt  (text report)
    - reports/attendance_confusion_matrix.png       (confusion matrix plot)
    - reports/attendance_feature_importance.png     (feature importance plot)
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import joblib

# Suppress harmless warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "campus_activity_processed.csv"
)
MODEL_PATH = os.path.join(PROJECT_ROOT, "saved_models", "attendance_model.pkl")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20

# Target column to predict
TARGET_COLUMN = "AttendanceRisk"

# Columns to exclude from features (target + other targets we don't use)
EXCLUDED_COLUMNS = ["AttendanceRisk", "CanteenCrowd", "LibraryStatus"]


# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the preprocessed campus activity dataset.

    Args:
        filepath: Path to the processed CSV file.

    Returns:
        DataFrame with encoded features and target.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Processed dataset not found at: {filepath}\n"
            f"Please run utils/preprocessing.py first."
        )

    print(f"Loading processed dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. Prepare Features and Target
# ---------------------------------------------------------------------------


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple:
    """
    Separate the DataFrame into feature matrix X and target vector y.

    Features: all columns except TARGET_COLUMN and EXCLUDED_COLUMNS.
    Target:   the TARGET_COLUMN (AttendanceRisk).

    Args:
        df: Processed DataFrame with all columns.

    Returns:
        X: Feature matrix (DataFrame).
        y: Target vector (Series).
    """
    # Features = everything except the target and excluded columns
    feature_columns = [
        col
        for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].copy()

    print(f"\nFeature columns ({len(feature_columns)}):")
    for col in feature_columns:
        print(f"  - {col}")

    print(f"\nTarget column: {TARGET_COLUMN}")
    print(f"Target classes: {sorted(y.unique())}")
    print(f"  -> {dict(zip(*np.unique(y, return_counts=True)))}")

    return X, y


# ---------------------------------------------------------------------------
# 3. Split Data
# ---------------------------------------------------------------------------


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple:
    """
    Split the data into training and testing sets.

    80% training, 20% testing with a fixed random seed for reproducibility.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        X_train, X_test, y_train, y_test as train-test splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    print(f"\nData split:")
    print(f"  Training:   {X_train.shape[0]} samples ({X_train.shape[1]} features)")
    print(f"  Testing:    {X_test.shape[0]} samples ({X_test.shape[1]} features)")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. Define Models
# ---------------------------------------------------------------------------


def get_models() -> dict:
    """
    Create and return a dictionary of classification models to train.

    Returns:
        Dict mapping model names to their scikit-learn estimators.
    """
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_SEED,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            random_state=RANDOM_SEED,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
    }
    return models


# ---------------------------------------------------------------------------
# 5. Train and Evaluate
# ---------------------------------------------------------------------------


def train_and_evaluate(
    models: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """
    Train every model and collect evaluation metrics.

    For each model:
        1. Train on X_train, y_train
        2. Predict on X_test
        3. Calculate accuracy, precision, recall, F1-score (weighted)
        4. Store metrics and predictions for later comparison

    Args:
        models: Dict of model_name -> estimator.
        X_train: Training features.
        X_test:  Test features.
        y_train: Training target.
        y_test:  Test target.

    Returns:
        Dict of model_name -> {
            "model":     trained estimator,
            "y_pred":    predictions,
            "accuracy":  float,
            "precision": float,
            "recall":    float,
            "f1":        float,
        }
    """
    results = {}

    print("\n" + "=" * 60)
    print("TRAINING AND EVALUATING MODELS")
    print("=" * 60)

    for name, model in models.items():
        print(f"\n>>> Training {name}...")

        try:
            # Train the model
            model.fit(X_train, y_train)

            # Make predictions on the test set
            y_pred = model.predict(X_test)

            # Calculate evaluation metrics (weighted for multiclass)
            accuracy  = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted")
            recall    = recall_score(y_test, y_pred, average="weighted")
            f1        = f1_score(y_test, y_pred, average="weighted")

            # Store results
            results[name] = {
                "model":     model,
                "y_pred":    y_pred,
                "accuracy":  accuracy,
                "precision": precision,
                "recall":    recall,
                "f1":        f1,
            }

            print(f"   Accuracy:  {accuracy:.4f}")
            print(f"   Precision: {precision:.4f}")
            print(f"   Recall:    {recall:.4f}")
            print(f"   F1 Score:  {f1:.4f}")

        except Exception as e:
            print(f"   ERROR training {name}: {e}")
            # Store a placeholder so we can still compare
            results[name] = {
                "model":     None,
                "y_pred":    None,
                "accuracy":  0.0,
                "precision": 0.0,
                "recall":    0.0,
                "f1":        0.0,
            }

    return results


# ---------------------------------------------------------------------------
# 6. Print Comparison Table
# ---------------------------------------------------------------------------


def print_comparison_table(results: dict) -> None:
    """
    Print a formatted comparison table of all model metrics.

    Args:
        results: Dict of model results from train_and_evaluate().
    """
    print("\n" + "=" * 60)
    print("MODEL COMPARISON TABLE")
    print("=" * 60)
    print(f"{'Model':<22} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 60)

    for name, metrics in results.items():
        print(
            f"{name:<22} "
            f"{metrics['accuracy']:.4f}     "
            f"{metrics['precision']:.4f}     "
            f"{metrics['recall']:.4f}     "
            f"{metrics['f1']:.4f}"
        )

    print("=" * 60)


# ---------------------------------------------------------------------------
# 7. Select Best Model
# ---------------------------------------------------------------------------


def select_best_model(results: dict) -> tuple:
    """
    Automatically select the model with the highest accuracy.

    Args:
        results: Dict of model results from train_and_evaluate().

    Returns:
        Tuple of (best_model_name, best_model_metrics).
    """
    best_name = max(results, key=lambda name: results[name]["accuracy"])
    best_metrics = results[best_name]

    print(f"\n>>> Best model selected: {best_name}")
    print(f"    Accuracy: {best_metrics['accuracy']:.4f}")

    return best_name, best_metrics


# ---------------------------------------------------------------------------
# 8. Save Model
# ---------------------------------------------------------------------------


def save_model(model: object, filepath: str) -> None:
    """
    Serialize the trained model to disk using joblib.

    Args:
        model:    Trained scikit-learn model object.
        filepath: Destination path for the .pkl file.
    """
    if model is None:
        print("ERROR: Cannot save None model. Skipping save.")
        return

    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        print(f"Model saved to: {filepath}")
    except Exception as e:
        print(f"ERROR saving model: {e}")


# ---------------------------------------------------------------------------
# 9. Generate Classification Report (Text)
# ---------------------------------------------------------------------------


def save_classification_report(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    filepath: str,
) -> None:
    """
    Generate and save a text classification report.

    The report includes precision, recall, F1-score per class, plus
    overall accuracy.

    Args:
        y_test:     True test labels.
        y_pred:     Predicted test labels.
        model_name: Name of the model used.
        filepath:   Destination .txt file path.
    """
    if y_pred is None:
        print("ERROR: No predictions available. Skipping classification report.")
        return

    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        report   = classification_report(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)

        with open(filepath, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("CAMPUS COMPANION AI - ATTENDANCE RISK PREDICTOR\n")
            f.write(f"Model: {model_name}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Accuracy: {accuracy:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write("-" * 60 + "\n")
            f.write(report)

        print(f"Classification report saved to: {filepath}")
    except Exception as e:
        print(f"ERROR saving classification report: {e}")


# ---------------------------------------------------------------------------
# 10. Generate Confusion Matrix (Image)
# ---------------------------------------------------------------------------


def save_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    class_names: list,
    filepath: str,
) -> None:
    """
    Generate and save a confusion matrix as a PNG image.

    Args:
        y_test:      True test labels.
        y_pred:      Predicted test labels.
        class_names: List of class label names for the axes.
        filepath:    Destination .png file path.
    """
    if y_pred is None:
        print("ERROR: No predictions available. Skipping confusion matrix.")
        return

    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title("Confusion Matrix - Attendance Risk Predictor", fontsize=14)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.savefig(filepath, dpi=100)
        plt.close()

        print(f"Confusion matrix saved to: {filepath}")
    except Exception as e:
        print(f"ERROR saving confusion matrix: {e}")


# ---------------------------------------------------------------------------
# 11. Generate Feature Importance (Image)
# ---------------------------------------------------------------------------


def save_feature_importance(
    model: object,
    feature_names: list,
    model_name: str,
    filepath: str,
) -> None:
    """
    Generate and save a feature importance bar chart as a PNG image.

    Supports:
        - Tree-based models (feature_importances_)
        - Linear models (coef_ as proxy)
    Skips gracefully if neither is available.

    Args:
        model:         Trained model object.
        feature_names: List of feature column names.
        model_name:    Name of the model (for the title).
        filepath:      Destination .png file path.
    """
    if model is None:
        print("  Skipping feature importance plot: model is None.")
        return

    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        importances = None

        if hasattr(model, "feature_importances_"):
            # Tree-based models: RandomForest, DecisionTree
            importances = model.feature_importances_
            title = f"Feature Importance - {model_name}"
            print(f"  Using model.feature_importances_")

        elif hasattr(model, "coef_"):
            # Linear models: LogisticRegression uses coefficients
            importances = np.mean(np.abs(model.coef_), axis=0)
            title = f"Feature Importance (|Coefficients|) - {model_name}"
            print(f"  Using model.coef_ (mean absolute)")

        else:
            print(
                f"  Skipping feature importance plot: {model_name} does not "
                f"support feature_importances_ or coef_."
            )
            return

        # Sort features by importance (descending)
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.barh(
            [feature_names[i] for i in indices],
            importances[indices],
            color="mediumpurple",
        )
        plt.xlabel("Importance")
        plt.title(title, fontsize=14)
        plt.gca().invert_yaxis()  # Highest importance at the top
        plt.tight_layout()
        plt.savefig(filepath, dpi=100)
        plt.close()

        print(f"Feature importance saved to: {filepath}")
    except Exception as e:
        print(f"ERROR saving feature importance: {e}")


# ---------------------------------------------------------------------------
# 12. Verify Output Files
# ---------------------------------------------------------------------------


def verify_outputs() -> bool:
    """
    Verify that all required output files exist after training.

    Returns:
        True if all files exist, False otherwise.
    """
    required_files = [
        MODEL_PATH,
        os.path.join(REPORTS_DIR, "attendance_classification_report.txt"),
        os.path.join(REPORTS_DIR, "attendance_confusion_matrix.png"),
        os.path.join(REPORTS_DIR, "attendance_feature_importance.png"),
    ]

    all_exist = True
    print("\n" + "-" * 40)
    print("VERIFYING OUTPUT FILES")
    print("-" * 40)

    for filepath in required_files:
        exists = os.path.exists(filepath)
        status = "EXISTS" if exists else "MISSING"
        if not exists:
            all_exist = False
        size_str = ""
        if exists:
            size_bytes = os.path.getsize(filepath)
            size_str = f"  ({size_bytes:,} bytes)"
        print(f"  [{status}] {os.path.basename(filepath)}{size_str}")

    return all_exist


# ---------------------------------------------------------------------------
# 13. Main Training Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Orchestrate the complete attendance risk model training pipeline.

    Steps:
        1.  Load processed data
        2.  Prepare features (X) and target (y)
        3.  Split into train/test (80/20, stratified)
        4.  Train 3 models and collect metrics
        5.  Print comparison table
        6.  Select the best model (highest accuracy)
        7.  Save the best model
        8.  Generate classification report (text)
        9.  Generate confusion matrix (image)
        10. Generate feature importance (image)
        11. Verify all output files
        12. Print final summary
    """
    print("=" * 60)
    print("CAMPUS COMPANION AI - ATTENDANCE RISK MODEL TRAINING")
    print("=" * 60)

    all_successful = True
    best_name    = None
    best_metrics = None
    report_path  = None
    cm_path      = None
    fi_path      = None

    try:
        # Step 1: Load data
        print("\n[Step 1/6] Loading data...")
        df = load_data(DATA_PATH)

        # Step 2: Prepare features and target
        print("\n[Step 2/6] Preparing features and target...")
        X, y = prepare_features_and_target(df)

        # Step 3: Split data
        print("\n[Step 3/6] Splitting data (80% train / 20% test)...")
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Step 4: Get models and train/evaluate
        print("\n[Step 4/6] Training and evaluating models...")
        models  = get_models()
        results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

        # Print comparison table
        print_comparison_table(results)

        # Step 5: Select best model
        print("\n[Step 5/6] Selecting best model...")
        best_name, best_metrics = select_best_model(results)

        # Step 6: Save artifacts
        print("\n[Step 6/6] Saving artifacts...")

        # Save the best model
        save_model(best_metrics["model"], MODEL_PATH)

        # Generate classification report
        report_path = os.path.join(REPORTS_DIR, "attendance_classification_report.txt")
        save_classification_report(
            y_test, best_metrics["y_pred"], best_name, report_path
        )

        # Get class names for plotting
        class_names  = sorted(y.unique())
        class_labels = [str(val) for val in class_names]

        # Generate confusion matrix
        cm_path = os.path.join(REPORTS_DIR, "attendance_confusion_matrix.png")
        save_confusion_matrix(y_test, best_metrics["y_pred"], class_labels, cm_path)

        # Generate feature importance
        fi_path = os.path.join(REPORTS_DIR, "attendance_feature_importance.png")
        save_feature_importance(
            best_metrics["model"],
            list(X.columns),
            best_name,
            fi_path,
        )

    except Exception as e:
        print(f"\nERROR during training pipeline: {e}")
        all_successful = False

    # -----------------------------------------------------------------------
    # Final Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)

    if all_successful and best_metrics is not None and best_metrics["model"] is not None:
        print("ATTENDANCE RISK MODEL TRAINING COMPLETED")
        print("=" * 60)
        print(f"\n  Best Model:             {best_name}")
        print(f"  Accuracy:               {best_metrics['accuracy']:.4f}")
        print(f"  Precision:              {best_metrics['precision']:.4f}")
        print(f"  Recall:                 {best_metrics['recall']:.4f}")
        print(f"  F1 Score:               {best_metrics['f1']:.4f}")
        print(f"\n  Model saved to:            {MODEL_PATH}")
        if report_path:
            print(f"  Report saved to:           {report_path}")
        if cm_path:
            print(f"  Confusion matrix saved to: {cm_path}")
        if fi_path:
            print(f"  Feature importance saved:  {fi_path}")
    else:
        print("ATTENDANCE RISK MODEL TRAINING FAILED")
        print("=" * 60)
        print("\n  Check the error messages above for details.")

    # -----------------------------------------------------------------------
    # Verify outputs
    # -----------------------------------------------------------------------
    print()
    outputs_ok = verify_outputs()

    if outputs_ok:
        print("\nAll output files verified successfully.")
    else:
        print("\nSome output files are missing. Check the logs above.")


if __name__ == "__main__":
    main()
