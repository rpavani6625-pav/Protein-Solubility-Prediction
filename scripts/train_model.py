"""Phase 3-5 CLI Script: Extract ESM-2 features, train & calibrate SVM, and evaluate."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is importable when executed as `python scripts/train_model.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_ESM_MODEL_NAME,
    DEFAULT_LONG_SEQ_STRATEGY,
    EMBEDDINGS_DIR,
    ESM_MAX_RESIDUES_PER_WINDOW,
    LABEL_COLUMN,
    SEQUENCE_COLUMN,
)
from src.data_loader import load_all_splits
from src.feature_extraction import (
    ESM2FeatureExtractor,
    FeatureExtractionConfig,
    get_embedding_cache_path,
    load_embeddings,
    save_embeddings,
)
from src.model_training import train_and_evaluate_svm
from src.preprocessing import preprocess_splits


def _maybe_subsample(df, max_samples: int | None):
    """Optionally take a stratified slice for lightweight development/testing runs."""
    if max_samples is None or max_samples >= len(df):
        return df

    # Preserve class proportions as closely as possible without fabricating data
    sampled_parts = []
    for label_val, group in df.groupby(LABEL_COLUMN):
        frac = len(group) / len(df)
        take = max(1, int(round(max_samples * frac)))
        take = min(take, len(group))
        sampled_parts.append(group.iloc[:take])
    combined = df.loc[np.concatenate([p.index.to_numpy() for p in sampled_parts])]
    return combined.sort_index().reset_index(drop=True)


def _get_or_extract_split(
    split_name: str,
    df,
    extractor: ESM2FeatureExtractor,
    batch_size: int,
    force_extract: bool,
    is_dev_subset: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached ESM-2 embeddings if compatible, otherwise extract and cache them."""
    suffix = f"{split_name}_dev_{len(df)}" if is_dev_subset else split_name
    cache_path = get_embedding_cache_path(suffix, EMBEDDINGS_DIR)

    if cache_path.exists() and not force_extract:
        try:
            X, y, meta = load_embeddings(cache_path)
            if (
                len(X) == len(df)
                and meta.get("model_name") == extractor.model_name
                and meta.get("long_seq_strategy") == extractor.long_seq_strategy
            ):
                print(f"[{split_name.upper()}] Loaded cached embeddings from {cache_path} ({X.shape})")
                return X, y
        except Exception:
            pass

    sequences = df[SEQUENCE_COLUMN].tolist()
    labels = df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    total_seqs = len(sequences)
    t0 = time.time()
    last_print = [0]

    def on_progress(done: int, total_chunks: int) -> None:
        pct = int(100 * done / max(total_chunks, 1))
        if pct >= last_print[0] + 10 or done == total_chunks:
            last_print[0] = pct
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (total_chunks - done) / max(rate, 1e-6)
            print(
                f"  [{split_name.upper()}] {done:,}/{total_chunks:,} windows ({pct}%) "
                f"| {rate:.1f} win/s | ETA {eta:.0f}s",
                flush=True,
            )

    print(
        f"[{split_name.upper()}] Extracting ESM-2 embeddings for {total_seqs:,} proteins "
        f"(model={extractor.model_name}, device={extractor.device}, batch_size={batch_size}, "
        f"strategy={extractor.long_seq_strategy})..."
    )
    embeddings = extractor.extract_embeddings(
        sequences=sequences,
        batch_size=batch_size,
        progress_callback=on_progress,
    )
    config = extractor.get_config(batch_size=batch_size)
    save_embeddings(cache_path, embeddings, labels, config)
    print(f"[{split_name.upper()}] Saved embeddings to {cache_path} in {time.time() - t0:.1f}s")
    return embeddings, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract ESM-2 embeddings and train a calibrated SVM solubility classifier."
    )
    parser.add_argument("--model-name", default=DEFAULT_ESM_MODEL_NAME, help="Hugging Face ESM-2 model ID.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for ESM-2.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument(
        "--strategy",
        default=DEFAULT_LONG_SEQ_STRATEGY,
        choices=["chunk", "truncate"],
        help="Strategy for sequences longer than 1022 residues.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract ESM-2 embeddings even if cached .npz files exist.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional lightweight dev/test cap per split (omit for full dataset training).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("=== Protein Solubility Prediction: Feature Extraction & SVM Training ===")

    try:
        raw_splits = load_all_splits()
        cleaned, dataset_summary = preprocess_splits(raw_splits, save_report=True)
    except Exception as exc:
        print(f"[ERROR] Failed to load or preprocess datasets: {exc}", file=sys.stderr)
        return 1

    is_dev = args.max_samples is not None
    if is_dev:
        print(f"[DEV MODE] Using up to {args.max_samples} samples per split for fast testing.")
        cleaned = {k: _maybe_subsample(v, args.max_samples) for k, v in cleaned.items()}

    extractor = ESM2FeatureExtractor(
        model_name=args.model_name,
        device=args.device,
        max_residues_per_window=ESM_MAX_RESIDUES_PER_WINDOW,
        long_seq_strategy=args.strategy,
    )

    try:
        X_valid, y_valid = _get_or_extract_split(
            "valid", cleaned["valid"], extractor, args.batch_size, args.force_extract, is_dev
        )
        X_test, y_test = _get_or_extract_split(
            "test", cleaned["test"], extractor, args.batch_size, args.force_extract, is_dev
        )
        X_train, y_train = _get_or_extract_split(
            "train", cleaned["train"], extractor, args.batch_size, args.force_extract, is_dev
        )
    except Exception as exc:
        print(f"[ERROR] ESM-2 feature extraction failed: {exc}", file=sys.stderr)
        return 1

    feature_config = FeatureExtractionConfig(
        model_name=args.model_name,
        max_residues_per_window=ESM_MAX_RESIDUES_PER_WINDOW,
        long_seq_strategy=args.strategy,
        batch_size=args.batch_size,
        pooling="residue_mean",
        embedding_dim=int(X_train.shape[1]),
    )

    print("Training SVM candidates on training split and tuning on validation split...")
    result = train_and_evaluate_svm(
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_test=X_test,
        y_test=y_test,
        feature_config=feature_config,
        dataset_summary=dataset_summary,
    )

    ev = result["evaluation"]
    vm = ev["validation_metrics"]
    tm = ev["test_metrics"]

    print("\n=== Training & Evaluation Complete ===")
    print(f"Selected Model : {ev['selected_model_description']}")
    print(f"Calibration    : {ev['calibration_method']}")
    print(
        f"Validation     : Acc={vm['accuracy']:.4f}, Prec={vm['precision']:.4f}, "
        f"Rec={vm['recall']:.4f}, F1={vm['f1_score']:.4f}, ROC-AUC={vm['roc_auc']}"
    )
    print(
        f"Test (Final)   : Acc={tm['accuracy']:.4f}, Prec={tm['precision']:.4f}, "
        f"Rec={tm['recall']:.4f}, F1={tm['f1_score']:.4f}, ROC-AUC={tm['roc_auc']}"
    )
    print(f"Saved model    : {result['model_path']}")
    print(f"Saved config   : {result['feature_config_path']}")
    print(f"Saved report   : {result['artifacts'].get('report_txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
