"""Central configuration and path management for Protein Solubility Prediction."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory (works cleanly on Windows and POSIX)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load optional .env file if present (never required for public ESM-2 weights)
load_dotenv(PROJECT_ROOT / ".env")

# Improve Windows & slow-connection UX for Hugging Face model downloads
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Directory structure
INPUT_DATA_DIR: Path = PROJECT_ROOT / "input_data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
EMBEDDINGS_DIR: Path = PROJECT_ROOT / "embeddings"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

# Expected dataset filenames and column names
TRAIN_CSV: Path = INPUT_DATA_DIR / "train.csv"
VALID_CSV: Path = INPUT_DATA_DIR / "valid.csv"
TEST_CSV: Path = INPUT_DATA_DIR / "test.csv"

LABEL_COLUMN: str = "label"
SEQUENCE_COLUMN: str = "aa_seq"

VALID_LABELS: dict[int, str] = {
    0: "Insoluble",
    1: "Soluble",
}

# Standard 20 canonical proteinogenic amino acids
STANDARD_AMINO_ACIDS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

AMINO_ACID_FULL_NAMES: dict[str, str] = {
    "A": "Alanine", "C": "Cysteine", "D": "Aspartic acid", "E": "Glutamic acid",
    "F": "Phenylalanine", "G": "Glycine", "H": "Histidine", "I": "Isoleucine",
    "K": "Lysine", "L": "Leucine", "M": "Methionine", "N": "Asparagine",
    "P": "Proline", "Q": "Glutamine", "R": "Arginine", "S": "Serine",
    "T": "Threonine", "V": "Valine", "W": "Tryptophan", "Y": "Tyrosine",
}

# ESM-2 pretrained model configuration
# facebook/esm2_t6_8M_UR50D is the official 8M-parameter ESM-2 model (320-dim embeddings),
# well suited for CPU/laptop execution while preserving true ESM-2 contextual representations.
DEFAULT_ESM_MODEL_NAME: str = os.getenv("ESM_MODEL_NAME", "facebook/esm2_t6_8M_UR50D")
DEFAULT_DEVICE: str = os.getenv("DEVICE", "auto")
HF_TOKEN: str | None = os.getenv("HF_TOKEN") or None

# ESM-2 supports up to 1024 tokens including <cls> and <eos> -> 1022 amino acid residues per window
ESM_MAX_RESIDUES_PER_WINDOW: int = 1022
DEFAULT_LONG_SEQ_STRATEGY: str = "chunk"  # "chunk" (mean-pool chunks) or "truncate"
DEFAULT_BATCH_SIZE: int = 8
RANDOM_STATE: int = 42

# Saved artifact paths
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "svm_solubility_model.joblib"
FEATURE_CONFIG_PATH: Path = MODELS_DIR / "feature_config.json"
TRAINING_METRICS_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"
DATASET_REPORT_JSON_PATH: Path = REPORTS_DIR / "dataset_summary.json"
DATASET_REPORT_TXT_PATH: Path = REPORTS_DIR / "dataset_summary.txt"


def ensure_directories() -> None:
    """Create output, model, and embedding directories if they do not exist."""
    for directory in (MODELS_DIR, EMBEDDINGS_DIR, GRAPHS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
