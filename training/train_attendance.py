"""
Attendance Risk Prediction - Model Training Script

This script handles the complete training pipeline for the attendance
risk prediction model. It loads the preprocessed student attendance
dataset, trains a classification model (e.g., Logistic Regression,
Random Forest Classifier) to identify students at risk of low attendance,
evaluates model performance using precision, recall, and F1-score,
and serializes the trained model to disk for later use in the Streamlit
application.

Output:
    - saved_models/attendance_model.pkl (trained model artifact)
    - saved_models/attendance_scaler.pkl (feature scaler)
"""

import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# Constants
DATA_PATH = os.path.join("data", "processed", "attendance_processed.csv")
MODEL_PATH = os.path.join("saved_models", "attendance_model.pkl")
SCALER_PATH = os.path.join("saved_models", "attendance_scaler.pkl")
RANDOM_SEED = 42


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the preprocessed attendance dataset from a CSV file.

    Args:
        filepath: Path to the processed attendance CSV file.

    Returns:
        DataFrame containing the student attendance data.
    """
    # TODO: Implement data loading logic
    pass


def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Separate features (X) and target variable (y), and split into
    training and testing sets.

    Args:
        df: Raw DataFrame with attendance data.

    Returns:
        X_train, X_test, y_train, y_test as train-test splits.
    """
    # TODO: Implement preprocessing and splitting logic
    pass


def train_model(
    X_train: np.ndarray, y_train: np.ndarray
) -> RandomForestClassifier:
    """
    Train the attendance risk prediction model.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        Trained RandomForestClassifier model.
    """
    # TODO: Implement model training logic
    pass


def evaluate_model(
    model: RandomForestClassifier, X_test: np.ndarray, y_test: np.ndarray
) -> dict:
    """
    Evaluate the trained model on the test set and return metrics.

    Args:
        model: Trained model.
        X_test: Test feature matrix.
        y_test: Test target vector.

    Returns:
        Dictionary containing evaluation metrics
        (accuracy, precision, recall, F1 score).
    """
    # TODO: Implement evaluation logic
    pass


def save_model(model: object, filepath: str) -> None:
    """
    Serialize the trained model to disk using joblib.

    Args:
        model: Trained model object.
        filepath: Destination path for the serialized model.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def main() -> None:
    """
    Orchestrate the attendance model training pipeline:
    load -> preprocess -> train -> evaluate -> save.
    """
    print("=" * 60)
    print("Attendance Risk Prediction - Model Training")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/4] Loading data...")
    df = load_data(DATA_PATH)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Step 2: Preprocess
    print("\n[2/4] Preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Step 3: Train model
    print("\n[3/4] Training model...")
    model = train_model(X_train, y_train)

    # Step 4: Evaluate
    print("\n[4/4] Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")

    # Save model
    save_model(model, MODEL_PATH)
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()