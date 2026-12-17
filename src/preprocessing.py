"""Sequence validation, dataset cleaning, leakage checks, and summary reporting."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATASET_REPORT_JSON_PATH,
    DATASET_REPORT_TXT_PATH,
    LABEL_COLUMN,
    REPORTS_DIR,
    SEQUENCE_COLUMN,
    STANDARD_AMINO_ACIDS,
    VALID_LABELS,
    ensure_directories,
)


@dataclass
class SequenceValidationResult:
    """Result of validating a single user-supplied protein amino acid sequence."""

    is_valid: bool
    cleaned_sequence: str
    error_message: str | None = None
    invalid_characters: list[str] | None = None
    length: int = 0


def clean_sequence_string(raw_sequence: str) -> str:
    """Normalize a sequence by stripping whitespace/newlines and uppercasing."""
    return "".join(raw_sequence.split()).upper()


def validate_sequence(
    raw_sequence: str | None,
    min_length: int = 5,
    max_length: int | None = None,
) -> SequenceValidationResult:
    """Validate an amino acid sequence against the 20 standard amino acids.

    Args:
        raw_sequence: Input string from user or dataset.
        min_length: Minimum allowed residue count (default 5 for inference).
        max_length: Optional maximum allowed residue count.

    Returns:
        SequenceValidationResult with validity status and helpful diagnostics.
    """
    if raw_sequence is None or not isinstance(raw_sequence, str):
        return SequenceValidationResult(
            is_valid=False,
            cleaned_sequence="",
            error_message="Sequence must be a non-empty text string.",
        )

    # Support FASTA header lines if a user pastes a single FASTA entry
    lines = [
        line.strip()
        for line in raw_sequence.strip().splitlines()
        if line.strip() and not line.strip().startswith(">")
    ]
    cleaned = clean_sequence_string("".join(lines))

    if not cleaned:
        return SequenceValidationResult(
            is_valid=False,
            cleaned_sequence="",
            error_message="Please enter a protein amino acid sequence.",
        )

    invalid_chars = sorted(set(cleaned) - STANDARD_AMINO_ACIDS)
    if invalid_chars:
        return SequenceValidationResult(
            is_valid=False,
            cleaned_sequence=cleaned,
            invalid_characters=invalid_chars,
            length=len(cleaned),
            error_message=(
                f"Invalid amino acid character(s) detected: {', '.join(invalid_chars)}. "
                f"Allowed characters are the 20 standard amino acids: "
                f"{''.join(sorted(STANDARD_AMINO_ACIDS))}."
            ),
        )

    if len(cleaned) < min_length:
        return SequenceValidationResult(
            is_valid=False,
            cleaned_sequence=cleaned,
            length=len(cleaned),
            error_message=(
                f"Sequence is too short ({len(cleaned)} residues). "
                f"Please provide at least {min_length} amino acids."
            ),
        )

    if max_length is not None and len(cleaned) > max_length:
        return SequenceValidationResult(
            is_valid=False,
            cleaned_sequence=cleaned,
            length=len(cleaned),
            error_message=(
                f"Sequence exceeds maximum supported length ({len(cleaned)} > {max_length})."
            ),
        )

    return SequenceValidationResult(
        is_valid=True,
        cleaned_sequence=cleaned,
        length=len(cleaned),
    )


def _clean_single_split(df: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean one split without silently altering provided labels."""
    initial_rows = int(len(df))
    work = df.copy()

    # 1. Handle missing values
    missing_mask = work[LABEL_COLUMN].isna() | work[SEQUENCE_COLUMN].isna()
    missing_count = int(missing_mask.sum())
    work = work.loc[~missing_mask].copy()

    # 2. Validate labels strictly (0 or 1 only; do not remap or alter labels)
    numeric_labels = pd.to_numeric(work[LABEL_COLUMN], errors="coerce")
    valid_label_mask = numeric_labels.isin(list(VALID_LABELS.keys())) & (
        numeric_labels == numeric_labels.round()
    )
    invalid_label_count = int((~valid_label_mask).sum())
    work = work.loc[valid_label_mask].copy()
    work[LABEL_COLUMN] = numeric_labels.loc[valid_label_mask].astype(int)

    # 3. Clean & validate amino acid sequences
    work[SEQUENCE_COLUMN] = work[SEQUENCE_COLUMN].astype(str).map(clean_sequence_string)
    valid_seq_mask = work[SEQUENCE_COLUMN].map(
        lambda s: len(s) > 0 and set(s).issubset(STANDARD_AMINO_ACIDS)
    )
    invalid_seq_count = int((~valid_seq_mask).sum())
    work = work.loc[valid_seq_mask].copy()

    # 4. Handle within-split duplicates carefully
    # First check if any duplicate sequence has conflicting labels -> remove all conflicting rows
    label_nunique = work.groupby(SEQUENCE_COLUMN)[LABEL_COLUMN].transform("nunique")
    conflicting_dup_mask = label_nunique > 1
    conflicting_dup_count = int(conflicting_dup_mask.sum())
    if conflicting_dup_count > 0:
        work = work.loc[~conflicting_dup_mask].copy()

    # Then drop exact sequence duplicates (same sequence and same label), keeping first
    before_dedup = int(len(work))
    work = work.drop_duplicates(subset=[SEQUENCE_COLUMN], keep="first").reset_index(drop=True)
    exact_dup_removed = before_dedup - int(len(work))

    stats = {
        "split": split_name,
        "initial_rows": initial_rows,
        "missing_rows_removed": missing_count,
        "invalid_label_rows_removed": invalid_label_count,
        "invalid_sequence_rows_removed": invalid_seq_count,
        "conflicting_duplicate_rows_removed": conflicting_dup_count,
        "exact_duplicates_removed": exact_dup_removed,
        "final_rows": int(len(work)),
    }
    return work, stats


def _compute_split_summary(df: pd.DataFrame, split_name: str, cleaning_stats: dict[str, Any]) -> dict[str, Any]:
    """Compute class distribution and sequence length summary statistics for a split."""
    label_counts = df[LABEL_COLUMN].value_counts().to_dict()
    soluble_count = int(label_counts.get(1, 0))
    insoluble_count = int(label_counts.get(0, 0))
    total = int(len(df))
    lengths = df[SEQUENCE_COLUMN].str.len()

    return {
        **cleaning_stats,
        "soluble_count": soluble_count,
        "insoluble_count": insoluble_count,
        "soluble_ratio": round(soluble_count / total, 4) if total else 0.0,
        "insoluble_ratio": round(insoluble_count / total, 4) if total else 0.0,
        "seq_length_min": int(lengths.min()) if total else 0,
        "seq_length_median": float(lengths.median()) if total else 0.0,
        "seq_length_mean": round(float(lengths.mean()), 2) if total else 0.0,
        "seq_length_p95": float(np.percentile(lengths, 95)) if total else 0.0,
        "seq_length_max": int(lengths.max()) if total else 0,
        "sequences_over_1022": int((lengths > 1022).sum()) if total else 0,
    }


def preprocess_splits(
    splits: dict[str, pd.DataFrame],
    save_report: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Validate, clean, deduplicate, and check leakage across train/valid/test splits.

    Validation and test splits are preserved intact (only invalid/missing rows would ever
    be removed if present). Any sequence appearing in valid or test is removed from train
    to guarantee zero data leakage.
    """
    cleaned: dict[str, pd.DataFrame] = {}
    cleaning_stats: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "valid", "test"):
        if split_name not in splits:
            raise KeyError(f"Missing expected split '{split_name}'.")
        df_clean, stats = _clean_single_split(splits[split_name], split_name)
        cleaned[split_name] = df_clean
        cleaning_stats[split_name] = stats

    # Prevent data leakage while preserving valid and test splits intact
    valid_seqs = set(cleaned["valid"][SEQUENCE_COLUMN])
    test_seqs = set(cleaned["test"][SEQUENCE_COLUMN])
    protected_seqs = valid_seqs | test_seqs

    train_df = cleaned["train"]
    leak_train_valid = int(train_df[SEQUENCE_COLUMN].isin(valid_seqs).sum())
    leak_train_test = int(train_df[SEQUENCE_COLUMN].isin(test_seqs).sum())
    leak_valid_test = int(cleaned["valid"][SEQUENCE_COLUMN].isin(test_seqs).sum())

    if leak_train_valid > 0 or leak_train_test > 0:
        cleaned["train"] = train_df.loc[
            ~train_df[SEQUENCE_COLUMN].isin(protected_seqs)
        ].reset_index(drop=True)
        cleaning_stats["train"]["leakage_rows_removed"] = int(
            len(train_df) - len(cleaned["train"])
        )
        cleaning_stats["train"]["final_rows"] = int(len(cleaned["train"]))
    else:
        cleaning_stats["train"]["leakage_rows_removed"] = 0

    cleaning_stats["valid"]["leakage_rows_removed"] = 0
    cleaning_stats["test"]["leakage_rows_removed"] = 0

    split_summaries = {
        name: _compute_split_summary(cleaned[name], name, cleaning_stats[name])
        for name in ("train", "valid", "test")
    }

    report: dict[str, Any] = {
        "splits": split_summaries,
        "cross_split_overlap": {
            "train_valid_overlap_before_removal": leak_train_valid,
            "train_test_overlap_before_removal": leak_train_test,
            "valid_test_overlap": leak_valid_test,
        },
        "total_records": sum(s["final_rows"] for s in split_summaries.values()),
    }

    if save_report:
        save_dataset_summary_report(report)

    return cleaned, report


def save_dataset_summary_report(
    report: dict[str, Any],
    json_path: Path = DATASET_REPORT_JSON_PATH,
    txt_path: Path = DATASET_REPORT_TXT_PATH,
) -> None:
    """Write dataset summary report in both JSON and readable text formats."""
    ensure_directories()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "============================================================",
        "PROTEIN SOLUBILITY DATASET SUMMARY REPORT",
        "============================================================",
        f"Total validated records across all splits: {report['total_records']:,}",
        "",
        "Cross-split sequence overlap:",
        f"  train <-> valid (before removal): {report['cross_split_overlap']['train_valid_overlap_before_removal']}",
        f"  train <-> test  (before removal): {report['cross_split_overlap']['train_test_overlap_before_removal']}",
        f"  valid <-> test                  : {report['cross_split_overlap']['valid_test_overlap']}",
        "",
    ]

    for split_name in ("train", "valid", "test"):
        s = report["splits"][split_name]
        lines.extend(
            [
                f"--- {split_name.upper()} SPLIT ---",
                f"  Initial rows                 : {s['initial_rows']:,}",
                f"  Final valid rows             : {s['final_rows']:,}",
                f"  Missing rows removed         : {s['missing_rows_removed']}",
                f"  Invalid labels removed       : {s['invalid_label_rows_removed']}",
                f"  Invalid sequences removed    : {s['invalid_sequence_rows_removed']}",
                f"  Duplicates removed           : {s['exact_duplicates_removed'] + s['conflicting_duplicate_rows_removed']}",
                f"  Leakage rows removed         : {s['leakage_rows_removed']}",
                f"  Soluble (1)                  : {s['soluble_count']:,} ({s['soluble_ratio']*100:.2f}%)",
                f"  Insoluble (0)                : {s['insoluble_count']:,} ({s['insoluble_ratio']*100:.2f}%)",
                f"  Sequence length (min/med/max): {s['seq_length_min']} / {s['seq_length_median']:.0f} / {s['seq_length_max']}",
                f"  Sequences > 1022 AA (chunked): {s['sequences_over_1022']:,}",
                "",
            ]
        )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
