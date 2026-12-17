"""Phase 2 CLI Script: Load, validate, clean, and summarize the three CSV datasets."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when executed as `python scripts/prepare_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_REPORT_JSON_PATH, DATASET_REPORT_TXT_PATH, GRAPHS_DIR
from src.data_loader import load_all_splits
from src.evaluation import plot_dataset_class_distribution
from src.preprocessing import preprocess_splits


def main() -> int:
    print("=== Protein Solubility Prediction: Dataset Validation & Preprocessing ===")
    try:
        splits = load_all_splits()
        cleaned, report = preprocess_splits(splits, save_report=True)
        plot_dataset_class_distribution(report, GRAPHS_DIR / "class_distribution.png")
    except Exception as exc:
        print(f"[ERROR] Dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Total validated records: {report['total_records']:,}")
    overlap = report["cross_split_overlap"]
    print(
        "Cross-split overlap -> "
        f"train/valid: {overlap['train_valid_overlap_before_removal']}, "
        f"train/test: {overlap['train_test_overlap_before_removal']}, "
        f"valid/test: {overlap['valid_test_overlap']}"
    )
    for split_name in ("train", "valid", "test"):
        s = report["splits"][split_name]
        print(
            f"  [{split_name.upper():5s}] rows={s['final_rows']:,} | "
            f"Soluble(1)={s['soluble_count']:,} ({s['soluble_ratio']*100:.2f}%) | "
            f"Insoluble(0)={s['insoluble_count']:,} ({s['insoluble_ratio']*100:.2f}%) | "
            f"len(min/med/max)={s['seq_length_min']}/{s['seq_length_median']:.0f}/{s['seq_length_max']}"
        )

    print(f"Saved JSON report : {DATASET_REPORT_JSON_PATH}")
    print(f"Saved text report : {DATASET_REPORT_TXT_PATH}")
    print(f"Saved distribution: {GRAPHS_DIR / 'class_distribution.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
