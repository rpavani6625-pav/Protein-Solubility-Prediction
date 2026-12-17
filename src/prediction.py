"""Inference pipeline for predicting protein solubility from amino acid sequences."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    AMINO_ACID_FULL_NAMES,
    FEATURE_CONFIG_PATH,
    MODEL_ARTIFACT_PATH,
    VALID_LABELS,
)
from src.feature_extraction import ESM2FeatureExtractor, ModelLoadError
from src.preprocessing import validate_sequence


class MissingModelArtifactError(FileNotFoundError):
    """Raised when the trained SVM model or feature configuration file is missing."""


@dataclass
class SolubilityPrediction:
    """Structured prediction output for a single protein sequence."""

    sequence: str
    sequence_length: int
    predicted_label: int
    predicted_class: str
    soluble_probability: float
    insoluble_probability: float
    confidence: float
    is_calibrated: bool
    sequence_composition: dict[str, float]
    explanation: str


def compute_sequence_biochem_summary(sequence: str) -> dict[str, float]:
    """Compute simple interpretable amino acid property ratios for user explanation."""
    n = max(len(sequence), 1)
    hydrophobic = set("AILMFWV")
    charged = set("DEKR")
    polar_uncharged = set("STNQYC")

    return {
        "hydrophobic_pct": round(100.0 * sum(aa in hydrophobic for aa in sequence) / n, 1),
        "charged_pct": round(100.0 * sum(aa in charged for aa in sequence) / n, 1),
        "polar_pct": round(100.0 * sum(aa in polar_uncharged for aa in sequence) / n, 1),
        "positive_pct": round(100.0 * sum(aa in set("KRH") for aa in sequence) / n, 1),
        "negative_pct": round(100.0 * sum(aa in set("DE") for aa in sequence) / n, 1),
    }


def _build_explanation(
    predicted_class: str,
    confidence: float,
    length: int,
    composition: dict[str, float],
    long_seq_strategy: str,
    max_window: int,
) -> str:
    """Generate a beginner-friendly biological and ML explanation of the prediction."""
    chunk_note = (
        f" Because your sequence has {length:,} amino acids (above ESM-2's {max_window}-residue window), "
        f"it was processed using the '{long_seq_strategy}' strategy."
        if length > max_window
        else ""
    )

    if predicted_class == "Soluble":
        interpretation = (
            f"The Support Vector Machine (SVM) classifier mapped the protein's ESM-2 contextual "
            f"embedding to the **Soluble** region with a calibrated confidence of **{confidence:.1%}**."
        )
    else:
        interpretation = (
            f"The Support Vector Machine (SVM) classifier mapped the protein's ESM-2 contextual "
            f"embedding to the **Insoluble** region with a calibrated confidence of **{confidence:.1%}**."
        )

    composition_note = (
        f" Sequence composition summary: {composition['charged_pct']}% charged residues (D/E/K/R), "
        f"{composition['hydrophobic_pct']}% hydrophobic residues (A/I/L/M/F/W/V), and "
        f"{composition['polar_pct']}% polar uncharged residues."
    )

    caveat = (
        " Note: Calibrated confidence measures statistical certainty learned from the training "
        "dataset and is not a guarantee of experimental solubility in every expression host or buffer."
    )
    return interpretation + chunk_note + composition_note + caveat


class ProteinSolubilityPredictor:
    """Loads the saved SVM model and ESM-2 feature extractor for real-time prediction."""

    def __init__(
        self,
        model_path: Path | str = MODEL_ARTIFACT_PATH,
        feature_config_path: Path | str = FEATURE_CONFIG_PATH,
        device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.feature_config_path = Path(feature_config_path)
        self.device = device
        self.classifier: Any = None
        self.feature_config: dict[str, Any] | None = None
        self.extractor: ESM2FeatureExtractor | None = None

    def load_artifacts(self) -> None:
        """Load the saved SVM pipeline and ESM-2 feature extractor without retraining."""
        if not self.model_path.exists():
            raise MissingModelArtifactError(
                f"Trained SVM model file not found at '{self.model_path}'. "
                "Please run 'python scripts/train_model.py' first to train and save the model."
            )
        if not self.feature_config_path.exists():
            raise MissingModelArtifactError(
                f"Feature extraction config not found at '{self.feature_config_path}'. "
                "Please run 'python scripts/train_model.py' first."
            )

        if self.classifier is None:
            self.classifier = joblib.load(self.model_path)

        if self.feature_config is None:
            with open(self.feature_config_path, "r", encoding="utf-8") as f:
                self.feature_config = json.load(f)

        if self.extractor is None:
            self.extractor = ESM2FeatureExtractor(
                model_name=self.feature_config["model_name"],
                device=self.device,
                max_residues_per_window=int(
                    self.feature_config.get("max_residues_per_window", 1022)
                ),
                long_seq_strategy=str(
                    self.feature_config.get("long_seq_strategy", "chunk")
                ),
            )
            # Load ESM-2 weights upfront so inference never fails silently
            self.extractor.load_model()

    def predict(self, raw_sequence: str) -> SolubilityPrediction:
        """Validate input, extract ESM-2 embedding, and run calibrated SVM prediction."""
        validation = validate_sequence(raw_sequence, min_length=5)
        if not validation.is_valid:
            raise ValueError(validation.error_message or "Invalid amino acid sequence.")

        self.load_artifacts()
        assert self.classifier is not None
        assert self.extractor is not None
        assert self.feature_config is not None

        cleaned_seq = validation.cleaned_sequence
        embedding = self.extractor.extract_embeddings([cleaned_seq], batch_size=1)

        # Ensure classifier truly executes
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(embedding)[0]
            insoluble_prob = float(probs[0])
            soluble_prob = float(probs[1])
            pred_label = 1 if soluble_prob >= 0.5 else 0
            is_calibrated = True
        else:
            pred_label = int(self.classifier.predict(embedding)[0])
            soluble_prob = 1.0 if pred_label == 1 else 0.0
            insoluble_prob = 1.0 - soluble_prob
            is_calibrated = False

        predicted_class = VALID_LABELS[pred_label]
        confidence = max(soluble_prob, insoluble_prob)
        composition = compute_sequence_biochem_summary(cleaned_seq)
        explanation = _build_explanation(
            predicted_class=predicted_class,
            confidence=confidence,
            length=len(cleaned_seq),
            composition=composition,
            long_seq_strategy=str(self.feature_config.get("long_seq_strategy", "chunk")),
            max_window=int(self.feature_config.get("max_residues_per_window", 1022)),
        )

        return SolubilityPrediction(
            sequence=cleaned_seq,
            sequence_length=len(cleaned_seq),
            predicted_label=pred_label,
            predicted_class=predicted_class,
            soluble_probability=soluble_prob,
            insoluble_probability=insoluble_prob,
            confidence=confidence,
            is_calibrated=is_calibrated,
            sequence_composition=composition,
            explanation=explanation,
        )
