"""Dataset loading and schema verification for train, valid, and test CSV files."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import (
    LABEL_COLUMN,
    SEQUENCE_COLUMN,
    TEST_CSV,
    TRAIN_CSV,
    VALID_CSV,
)


class DatasetValidationError(ValueError):
    """Raised when a required dataset file is missing or fails schema validation."""


def load_csv_dataset(file_path: Path | str, split_name: str = "dataset") -> pd.DataFrame:
    """Load a protein solubility CSV dataset and verify required columns.

    Args:
        file_path: Path to the CSV file.
        split_name: Human-readable split name (e.g., 'train', 'valid', 'test').

    Returns:
        Loaded pandas DataFrame with verified columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        DatasetValidationError: If the file is empty or missing required columns.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {split_name} dataset at '{path}'. "
            "Please place train.csv, valid.csv, and test.csv inside the input_data/ folder."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Failed to read {split_name} CSV file '{path}': {exc}"
        ) from exc

    if df.empty:
        raise DatasetValidationError(f"The {split_name} dataset '{path}' is empty.")

    required_columns = {LABEL_COLUMN, SEQUENCE_COLUMN}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise DatasetValidationError(
            f"The {split_name} dataset '{path}' is missing required column(s): "
            f"{sorted(missing_columns)}. Found columns: {list(df.columns)}"
        )

    # Keep only the expected columns in canonical order to avoid accidental extra-column drift
    return df[[LABEL_COLUMN, SEQUENCE_COLUMN]].copy()


def load_all_splits(
    train_path: Path | str = TRAIN_CSV,
    valid_path: Path | str = VALID_CSV,
    test_path: Path | str = TEST_CSV,
) -> dict[str, pd.DataFrame]:
    """Load train, valid, and test CSV splits and return them as a dictionary."""
    return {
        "train": load_csv_dataset(train_path, split_name="train"),
        "valid": load_csv_dataset(valid_path, split_name="valid"),
        "test": load_csv_dataset(test_path, split_name="test"),
    }
