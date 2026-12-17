"""Unit and integration tests for dataset loading, preprocessing, feature extraction, and prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_CONFIG_PATH, MODEL_ARTIFACT_PATH, TEST_CSV, TRAIN_CSV, VALID_CSV
from src.data_loader import DatasetValidationError, load_all_splits, load_csv_dataset
from src.feature_extraction import FeatureExtractionConfig
from src.model_training import train_and_evaluate_svm
from src.prediction import MissingModelArtifactError, ProteinSolubilityPredictor
from src.preprocessing import preprocess_splits, validate_sequence


def test_validate_sequence_accepts_valid_and_fasta() -> None:
    res = validate_sequence(">sp|P12345|TEST\nMKVLIVESEFL\nHQDTWVGNA")
    assert res.is_valid is True
    assert res.cleaned_sequence == "MKVLIVESEFLHQDTWVGNA"
    assert res.length == 20


def test_validate_sequence_rejects_invalid_inputs() -> None:
    assert validate_sequence("").is_valid is False
    assert validate_sequence("ACDE").is_valid is False  # < 5 residues
    bad = validate_sequence("ACDEF123XZ")
    assert bad.is_valid is False
    assert bad.invalid_characters is not None
    assert set(bad.invalid_characters) == {"1", "2", "3", "X", "Z"}


def test_load_csv_dataset_missing_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"wrong_col": [1], "aa_seq": ["ACDEFGH"]}).to_csv(bad_csv, index=False)
    with pytest.raises(DatasetValidationError):
        load_csv_dataset(bad_csv, split_name="bad")


def test_preprocess_splits_handles_missing_dups_and_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "label": [1, 0, 1, 0, None, 1, 1],
            "aa_seq": [
                "ACDEFGHIKL",  # valid
                "MNPQRSTVWY",  # overlaps valid -> removed from train
                "ACDEFGHIKL",  # exact dup -> removed
                "INVALID123",  # invalid chars -> removed
                "ACDEFGHIKL",  # missing label -> removed
                "GGGGGGGGGG",  # conflicting label 1 vs 0 -> both removed
                "KKKKKKKKKK",  # valid unique
            ],
        }
    )
    # Add conflicting label row for GGGGGGGGGG
    train_df = pd.concat(
        [train_df, pd.DataFrame({"label": [0], "aa_seq": ["GGGGGGGGGG"]})],
        ignore_index=True,
    )
    valid_df = pd.DataFrame({"label": [0], "aa_seq": ["MNPQRSTVWY"]})
    test_df = pd.DataFrame({"label": [1], "aa_seq": ["WWWWWWWWWW"]})

    cleaned, report = preprocess_splits(
        {"train": train_df, "valid": valid_df, "test": test_df},
        save_report=False,
    )
    assert set(cleaned["train"]["aa_seq"]) == {"ACDEFGHIKL", "KKKKKKKKKK"}
    assert len(cleaned["valid"]) == 1
    assert len(cleaned["test"]) == 1
    assert report["cross_split_overlap"]["train_valid_overlap_before_removal"] == 1


def test_provided_datasets_present_and_valid() -> None:
    splits = load_all_splits(TRAIN_CSV, VALID_CSV, TEST_CSV)
    assert len(splits["train"]) == 62478
    assert len(splits["valid"]) == 6942
    assert len(splits["test"]) == 2001


def test_svm_training_pipeline_and_calibration(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(80, 16)).astype(np.float32)
    y_train = (X_train[:, 0] > 0).astype(np.int64)
    X_valid = rng.normal(size=(30, 16)).astype(np.float32)
    y_valid = (X_valid[:, 0] > 0).astype(np.int64)
    X_test = rng.normal(size=(30, 16)).astype(np.float32)
    y_test = (X_test[:, 0] > 0).astype(np.int64)

    model_file = tmp_path / "model.joblib"
    cfg_file = tmp_path / "feature_config.json"
    fc = FeatureExtractionConfig(model_name="facebook/esm2_t6_8M_UR50D", embedding_dim=16)

    result = train_and_evaluate_svm(
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_test=X_test,
        y_test=y_test,
        feature_config=fc,
        model_path=model_file,
        feature_config_path=cfg_file,
        cv_folds=3,
    )
    assert model_file.exists()
    assert cfg_file.exists()
    assert 0.0 <= result["evaluation"]["test_metrics"]["accuracy"] <= 1.0


def test_missing_model_raises_error(tmp_path: Path) -> None:
    predictor = ProteinSolubilityPredictor(
        model_path=tmp_path / "nonexistent.joblib",
        feature_config_path=tmp_path / "nonexistent.json",
    )
    with pytest.raises(MissingModelArtifactError):
        predictor.predict("ACDEFGHIKLMNPQRSTVWY")


def test_saved_model_inference_if_trained() -> None:
    if not MODEL_ARTIFACT_PATH.exists() or not FEATURE_CONFIG_PATH.exists():
        pytest.skip("Trained model artifacts not yet generated.")
    predictor = ProteinSolubilityPredictor()
    res = predictor.predict("MKVLIVESEFLHQDTWVGNAVERLADALSQQNVTVIKSTSFDDGFAIL")
    assert res.predicted_class in {"Soluble", "Insoluble"}
    assert 0.0 <= res.soluble_probability <= 1.0
    assert 0.0 <= res.insoluble_probability <= 1.0
    assert abs((res.soluble_probability + res.insoluble_probability) - 1.0) < 1e-4


def test_streamlit_app_renders_all_pages() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in ("Protein Prediction", "Model Information", "About Project"):
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        if page_name == "Protein Prediction":
            # Verify input validation prevents invalid sequences from running
            at.text_area[0].set_value("123INVALID").run()
            at.button[3].click().run()  # Predict Solubility button
            assert len(at.error) >= 1

