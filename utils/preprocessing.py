"""
Campus Companion AI - Data Preprocessing Module

This module handles all data preprocessing for the Campus Companion AI project.
It is designed to be reusable by all three machine learning models (canteen crowd,
library seats, and attendance risk).

The pipeline:
    1. Load the master raw dataset from data/raw/campus_activity.csv
    2. Validate that all required columns are present
    3. Check for missing values and duplicate rows
    4. Print comprehensive dataset information
    5. LabelEncode all categorical columns
    6. Save each fitted LabelEncoder to saved_models/encoders/ for inference reuse
    7. Save the processed dataset to data/processed/campus_activity_processed.csv
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, List, Dict
import joblib

# ---------------------------------------------------------------------------
# Project paths (relative to this file's location)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "campus_activity.csv")
PROCESSED_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "campus_activity_processed.csv"
)
ENCODERS_DIR = os.path.join(PROJECT_ROOT, "saved_models", "encoders")

# ---------------------------------------------------------------------------
# Column lists
# ---------------------------------------------------------------------------

# All 15 required columns in the master dataset
REQUIRED_COLUMNS = [
    "DayOfWeek",
    "TimeSlot",
    "Weather",
    "ExamWeek",
    "LunchBreak",
    "ClassesJustEnded",
    "StudentCountNearby",
    "LibrarySeatsAvailable",
    "AttendancePercentage",
    "ClassesMissed",
    "ClassesRemaining",
    "PlannedLeaveDays",
    "CanteenCrowd",
    "LibraryStatus",
    "AttendanceRisk",
]

# Columns that contain categorical (string) data and must be encoded
CATEGORICAL_COLUMNS = [
    "DayOfWeek",
    "TimeSlot",
    "Weather",
    "ExamWeek",
    "LunchBreak",
    "ClassesJustEnded",
    "CanteenCrowd",
    "LibraryStatus",
    "AttendanceRisk",
]

# Columns that are already numerical and should be left unchanged
NUMERICAL_COLUMNS = [
    "StudentCountNearby",
    "LibrarySeatsAvailable",
    "AttendancePercentage",
    "ClassesMissed",
    "ClassesRemaining",
    "PlannedLeaveDays",
]

# Friendly names for encoder files (used as filenames)
ENCODER_FILE_NAMES = {
    "DayOfWeek": "day_encoder.pkl",
    "TimeSlot": "timeslot_encoder.pkl",
    "Weather": "weather_encoder.pkl",
    "ExamWeek": "examweek_encoder.pkl",
    "LunchBreak": "lunchbreak_encoder.pkl",
    "ClassesJustEnded": "classes_just_ended_encoder.pkl",
    "CanteenCrowd": "canteen_crowd_encoder.pkl",
    "LibraryStatus": "library_status_encoder.pkl",
    "AttendanceRisk": "attendance_risk_encoder.pkl",
}


# ---------------------------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------------------------


def load_dataset(filepath: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the master dataset from a CSV file.

    Reads the raw campus activity CSV into a pandas DataFrame.
    Prints a confirmation message once loaded.

    Args:
        filepath: Path to the CSV file. Defaults to RAW_DATA_PATH.

    Returns:
        DataFrame containing the raw campus activity data.

    Raises:
        FileNotFoundError: If the CSV file does not exist at the given path.
    """
    # Check if the file exists before attempting to read
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            f"Please run training/generate_dataset.py first to create it."
        )

    print(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 2. Validate Dataset
# ---------------------------------------------------------------------------


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Validate that the dataset contains all required columns.

    Checks every column listed in REQUIRED_COLUMNS exists in the DataFrame.
    Raises a clear error if any column is missing, so the issue can be
    fixed before preprocessing continues.

    Args:
        df: The DataFrame to validate.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"The dataset is missing {len(missing_columns)} required column(s):\n"
            f"  Missing: {missing_columns}\n"
            f"  Found:   {list(df.columns)}\n"
            f"  Expected: {REQUIRED_COLUMNS}"
        )

    print("Dataset validation passed. All required columns are present.")


# ---------------------------------------------------------------------------
# 3. Print Dataset Information
# ---------------------------------------------------------------------------


def print_dataset_info(df: pd.DataFrame) -> None:
    """
    Print comprehensive information about the dataset.

    Displays:
        - Shape (rows, columns)
        - Data types of each column
        - Count of missing values per column
        - Number of duplicate rows
        - Unique values in each categorical column

    Args:
        df: The DataFrame to describe.
    """
    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    # Shape
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")

    # Data types
    print(f"\nData Types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col:25s} {str(dtype)}")

    # Missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"\nMissing Values:")
    if total_missing == 0:
        print("  No missing values found.")
    else:
        for col, count in missing[missing > 0].items():
            print(f"  {col:25s} {count} missing")

    # Duplicate rows
    duplicate_count = df.duplicated().sum()
    print(f"\nDuplicate Rows: {duplicate_count}")

    # Show unique values for categorical columns
    print(f"\nCategorical Column Unique Values:")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            unique_vals = df[col].unique()
            print(f"  {col:25s} {len(unique_vals)} values: {sorted(unique_vals)}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# 4. Encode Features
# ---------------------------------------------------------------------------


def encode_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encode all categorical columns using sklearn's LabelEncoder.

    Each categorical column (e.g., 'DayOfWeek', 'Weather') is transformed
    from string labels into integer values. A separate LabelEncoder is
    fitted for each column and returned in a dictionary so it can be saved
    and reused during inference on new data.

    Numerical columns are left completely unchanged.

    Args:
        df: DataFrame with raw categorical data.

    Returns:
        Tuple of:
            - Transformed DataFrame with encoded categorical columns.
            - Dictionary mapping column names to their fitted LabelEncoder.
    """
    df_encoded = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    print(f"\nEncoding {len(CATEGORICAL_COLUMNS)} categorical columns...")

    for col in CATEGORICAL_COLUMNS:
        if col not in df_encoded.columns:
            print(f"  WARNING: Column '{col}' not found. Skipping.")
            continue

        # Create and fit the LabelEncoder on this column
        encoder = LabelEncoder()
        df_encoded[col] = encoder.fit_transform(df_encoded[col])

        # Store the fitted encoder for later saving
        encoders[col] = encoder

        # Show what was encoded
        print(f"  [{col}] -> {len(encoder.classes_)} classes: {list(encoder.classes_)}")

    return df_encoded, encoders


# ---------------------------------------------------------------------------
# 5. Save Encoders
# ---------------------------------------------------------------------------


def save_encoders(encoders: Dict[str, LabelEncoder], directory: str = ENCODERS_DIR) -> None:
    """
    Save every fitted LabelEncoder as a separate .pkl file.

    Each encoder is saved using joblib.dump() and can be loaded later
    during model inference to transform new input data in the same way.

    Files are saved in: saved_models/encoders/

    Example files created:
        - saved_models/encoders/day_encoder.pkl
        - saved_models/encoders/weather_encoder.pkl
        - saved_models/encoders/canteen_crowd_encoder.pkl

    Args:
        encoders: Dictionary of column_name -> fitted LabelEncoder.
        directory: Folder path where encoder files will be saved.
    """
    # Create the encoders directory if it doesn't exist
    os.makedirs(directory, exist_ok=True)

    print(f"\nSaving {len(encoders)} encoders to: {directory}")

    for col, encoder in encoders.items():
        # Determine the filename for this encoder
        filename = ENCODER_FILE_NAMES.get(col, f"{col.lower()}_encoder.pkl")
        filepath = os.path.join(directory, filename)

        joblib.dump(encoder, filepath)
        print(f"  Saved: {filename}")

    print("All encoders saved successfully.")


# ---------------------------------------------------------------------------
# 6. Save Processed Dataset
# ---------------------------------------------------------------------------


def save_processed_dataset(df: pd.DataFrame, filepath: str = PROCESSED_DATA_PATH) -> None:
    """
    Save the fully processed (encoded) dataset to a CSV file.

    The processed dataset has all categorical columns converted to integers
    via LabelEncoder, making it ready for model training.

    Args:
        df: The processed DataFrame to save.
        filepath: Destination path for the CSV file.
    """
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    df.to_csv(filepath, index=False)
    print(f"\nProcessed dataset saved to: {filepath}")


# ---------------------------------------------------------------------------
# 7. Main Preprocessing Pipeline
# ---------------------------------------------------------------------------


def run_preprocessing_pipeline(
    raw_path: str = RAW_DATA_PATH,
    processed_path: str = PROCESSED_DATA_PATH,
    encoders_dir: str = ENCODERS_DIR,
) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline end-to-end.

    Steps:
        1.  Load the raw dataset
        2.  Validate all required columns exist
        3.  Print dataset information (shape, dtypes, missing values, duplicates)
        4.  Encode categorical columns using LabelEncoder
        5.  Save each fitted encoder to saved_models/encoders/
        6.  Save the processed dataset to data/processed/
        7.  Print a final summary

    Args:
        raw_path: Path to the raw CSV file.
        processed_path: Path where the processed CSV will be saved.
        encoders_dir: Directory where encoder .pkl files will be saved.

    Returns:
        The fully processed DataFrame with encoded categorical columns.
    """
    print("=" * 60)
    print("CAMPUS COMPANION AI - DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Load
    print("\n[Step 1/6] Loading dataset...")
    df = load_dataset(raw_path)

    # Step 2: Validate
    print("\n[Step 2/6] Validating dataset...")
    validate_dataset(df)

    # Step 3: Print info
    print("\n[Step 3/6] Dataset information...")
    print_dataset_info(df)

    # Step 4: Encode
    print("\n[Step 4/6] Encoding categorical features...")
    df_encoded, encoders = encode_features(df)

    # Step 5: Save encoders
    print("\n[Step 5/6] Saving encoders...")
    save_encoders(encoders, encoders_dir)

    # Step 6: Save processed dataset
    print("\n[Step 6/6] Saving processed dataset...")
    save_processed_dataset(df_encoded, processed_path)

    # --- Final Summary ---
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY.")
    print("=" * 60)
    print(f"\n  Processed dataset shape: {df_encoded.shape}")
    print(f"  Encoded columns ({len(CATEGORICAL_COLUMNS)}):")
    for col in CATEGORICAL_COLUMNS:
        if col in df_encoded.columns:
            print(f"    - {col} ({ENCODER_FILE_NAMES[col]})")
    print(f"\n  Saved dataset: {processed_path}")
    print(f"  Encoders:      {encoders_dir}")
    print("=" * 60)

    return df_encoded


# ---------------------------------------------------------------------------
# Entry point when script is run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    When this script is run directly (python utils/preprocessing.py),
    it executes the full preprocessing pipeline from start to finish.
    """
    run_preprocessing_pipeline()