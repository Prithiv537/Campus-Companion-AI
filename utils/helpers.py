"""
General Helper Functions

This module provides general-purpose utility functions used across
the Campus Companion AI project. This includes model loading utilities,
configuration management, logging setup, file I/O helpers, and other
convenience functions that support the main application and training
scripts.
"""

import os
import json
import logging
from typing import Any, Optional
import joblib


# Logger configuration
def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """
    Configure and return a logger instance for the given module.

    Args:
        name: Logger name (typically __name__).
        log_file: Optional path to a log file. If None, logs to console only.

    Returns:
        Configured Logger instance.
    """
    # TODO: Implement logger setup with both file and console handlers
    pass


def load_model(model_path: str) -> Any:
    """
    Load a serialized model from disk using joblib.

    Args:
        model_path: Path to the serialized .pkl model file.

    Returns:
        Deserialized model object.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    return joblib.load(model_path)


def load_scaler(scaler_path: str) -> Any:
    """
    Load a serialized scaler from disk using joblib.

    Args:
        scaler_path: Path to the serialized .pkl scaler file.

    Returns:
        Deserialized scaler object.
    """
    # TODO: Implement scaler loading
    pass


def save_metadata(metadata: dict, filepath: str) -> None:
    """
    Save training metadata (metrics, parameters) to a JSON file.

    Args:
        metadata: Dictionary containing training metadata.
        filepath: Destination path for the JSON file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(metadata, f, indent=4)


def load_metadata(filepath: str) -> dict:
    """
    Load training metadata from a JSON file.

    Args:
        filepath: Path to the JSON metadata file.

    Returns:
        Dictionary of metadata.
    """
    # TODO: Implement metadata loading
    pass


def ensure_dir(directory: str) -> None:
    """
    Create a directory if it does not already exist.

    Args:
        directory: Path to the directory.
    """
    os.makedirs(directory, exist_ok=True)


def get_project_root() -> str:
    """
    Get the absolute path to the project root directory.

    Returns:
        Absolute path string to CampusCompanionAI root.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))