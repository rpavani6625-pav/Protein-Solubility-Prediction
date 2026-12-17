"""ESM-2 pretrained protein language model feature extraction module."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_ESM_MODEL_NAME,
    DEFAULT_LONG_SEQ_STRATEGY,
    EMBEDDINGS_DIR,
    ESM_MAX_RESIDUES_PER_WINDOW,
    HF_TOKEN,
    ensure_directories,
)


class ModelLoadError(RuntimeError):
    """Raised when the pretrained ESM-2 model cannot be loaded."""


@dataclass
class FeatureExtractionConfig:
    """Configuration metadata for ESM-2 embedding extraction."""

    model_name: str = DEFAULT_ESM_MODEL_NAME
    max_residues_per_window: int = ESM_MAX_RESIDUES_PER_WINDOW
    long_seq_strategy: str = DEFAULT_LONG_SEQ_STRATEGY
    batch_size: int = DEFAULT_BATCH_SIZE
    pooling: str = "residue_mean"
    embedding_dim: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_device(device: str = DEFAULT_DEVICE) -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    requested = (device or "auto").strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


class ESM2FeatureExtractor:
    """Extract memory-efficient mean-pooled sequence embeddings using pretrained ESM-2."""

    def __init__(
        self,
        model_name: str = DEFAULT_ESM_MODEL_NAME,
        device: str = DEFAULT_DEVICE,
        max_residues_per_window: int = ESM_MAX_RESIDUES_PER_WINDOW,
        long_seq_strategy: str = DEFAULT_LONG_SEQ_STRATEGY,
        hf_token: str | None = HF_TOKEN,
    ) -> None:
        if long_seq_strategy not in {"chunk", "truncate"}:
            raise ValueError(
                f"Unsupported long_seq_strategy '{long_seq_strategy}'. Use 'chunk' or 'truncate'."
            )

        self.model_name = model_name
        self.device = resolve_device(device)
        self.max_residues_per_window = max_residues_per_window
        self.long_seq_strategy = long_seq_strategy
        self.hf_token = hf_token
        self.tokenizer = None
        self.model = None
        self.embedding_dim: int | None = None

    def load_model(self) -> None:
        """Load pretrained ESM-2 tokenizer and model weights (never trained from scratch)."""
        if self.model is not None and self.tokenizer is not None:
            return

        token_kwargs = {"token": self.hf_token} if self.hf_token else {}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **token_kwargs)
            try:
                self.model = AutoModel.from_pretrained(
                    self.model_name, add_pooling_layer=False, **token_kwargs
                )
            except TypeError:
                self.model = AutoModel.from_pretrained(self.model_name, **token_kwargs)
            self.model.to(self.device)
            self.model.eval()
            self.embedding_dim = int(self.model.config.hidden_size)
        except Exception as exc:
            raise ModelLoadError(
                f"Unable to load pretrained ESM-2 model '{self.model_name}'. "
                "If this is your first run, ensure an active internet connection is available "
                "to download the public model weights from Hugging Face Hub, or verify your "
                f"local Hugging Face cache. Underlying error: {exc}"
            ) from exc

    def _prepare_chunks(self, sequences: Sequence[str]) -> tuple[list[str], list[int], list[int]]:
        """Split long sequences according to the configured strategy.

        Returns:
            chunks: List of sequence windows (each <= max_residues_per_window).
            seq_indices: Original sequence index for each chunk.
            chunk_lengths: Residue length of each chunk (used for weighted pooling).
        """
        chunks: list[str] = []
        seq_indices: list[int] = []
        chunk_lengths: list[int] = []

        limit = self.max_residues_per_window
        for idx, seq in enumerate(sequences):
            clean = seq.strip().upper()
            if len(clean) <= limit:
                chunks.append(clean)
                seq_indices.append(idx)
                chunk_lengths.append(len(clean))
            elif self.long_seq_strategy == "truncate":
                truncated = clean[:limit]
                chunks.append(truncated)
                seq_indices.append(idx)
                chunk_lengths.append(len(truncated))
            else:
                for start in range(0, len(clean), limit):
                    window = clean[start : start + limit]
                    chunks.append(window)
                    seq_indices.append(idx)
                    chunk_lengths.append(len(window))

        return chunks, seq_indices, chunk_lengths

    def _encode_chunk_batch(self, batch_chunks: Sequence[str]) -> np.ndarray:
        """Tokenize and mean-pool amino acid token embeddings for a single batch."""
        assert self.tokenizer is not None and self.model is not None

        encoded = self.tokenizer(
            list(batch_chunks),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_residues_per_window + 2,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)

            # Exclude special tokens (<cls>, <eos>, <pad>) so pooling covers residues only
            residue_mask = attention_mask.bool()
            for special_id in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
            ):
                if special_id is not None:
                    residue_mask = residue_mask & (input_ids != special_id)

            mask_expanded = residue_mask.unsqueeze(-1).type_as(hidden_states)
            summed = (hidden_states * mask_expanded).sum(dim=1)
            counts = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = (summed / counts).cpu().numpy().astype(np.float32)

        return pooled

    def extract_embeddings(
        self,
        sequences: Sequence[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Extract L2-unnormalized ESM-2 embeddings for a list of protein sequences.

        Sequences are sorted by length during batching to minimize padding overhead and
        memory usage, then restored to their exact original order.
        """
        if len(sequences) == 0:
            raise ValueError("Cannot extract embeddings from an empty sequence list.")

        self.load_model()
        assert self.embedding_dim is not None

        chunks, seq_indices, chunk_lengths = self._prepare_chunks(sequences)
        num_chunks = len(chunks)

        # Length-sorted batching significantly reduces padding waste on CPU and GPU
        order = sorted(range(num_chunks), key=lambda i: chunk_lengths[i])
        chunk_embeddings = np.zeros((num_chunks, self.embedding_dim), dtype=np.float32)

        processed = 0
        for start in range(0, num_chunks, batch_size):
            batch_order = order[start : start + batch_size]
            batch_texts = [chunks[i] for i in batch_order]
            batch_vecs = self._encode_chunk_batch(batch_texts)
            for pos, orig_chunk_idx in enumerate(batch_order):
                chunk_embeddings[orig_chunk_idx] = batch_vecs[pos]

            processed += len(batch_order)
            if progress_callback is not None:
                progress_callback(processed, num_chunks)

        # Aggregate chunk embeddings back into one embedding per original protein
        num_sequences = len(sequences)
        protein_embeddings = np.zeros((num_sequences, self.embedding_dim), dtype=np.float32)
        total_weights = np.zeros((num_sequences, 1), dtype=np.float32)

        for chunk_idx, orig_seq_idx in enumerate(seq_indices):
            weight = float(chunk_lengths[chunk_idx])
            protein_embeddings[orig_seq_idx] += chunk_embeddings[chunk_idx] * weight
            total_weights[orig_seq_idx, 0] += weight

        protein_embeddings /= np.maximum(total_weights, 1.0)
        return protein_embeddings

    def get_config(self, batch_size: int = DEFAULT_BATCH_SIZE) -> FeatureExtractionConfig:
        """Return serializable configuration metadata for this feature extractor."""
        return FeatureExtractionConfig(
            model_name=self.model_name,
            max_residues_per_window=self.max_residues_per_window,
            long_seq_strategy=self.long_seq_strategy,
            batch_size=batch_size,
            pooling="residue_mean",
            embedding_dim=self.embedding_dim,
        )


def save_embeddings(
    output_path: Path | str,
    embeddings: np.ndarray,
    labels: np.ndarray,
    config: FeatureExtractionConfig,
) -> Path:
    """Persist extracted embeddings and labels to compressed .npz format."""
    ensure_directories()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=embeddings.astype(np.float32),
        labels=labels.astype(np.int64),
        metadata=json.dumps(config.to_dict()),
    )
    return path


def load_embeddings(file_path: Path | str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load cached embeddings, labels, and metadata from an .npz file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cached embeddings file not found: '{path}'")

    with np.load(path, allow_pickle=False) as data:
        embeddings = data["embeddings"]
        labels = data["labels"]
        metadata_raw = data["metadata"].item() if "metadata" in data else "{}"
        metadata = json.loads(metadata_raw) if isinstance(metadata_raw, str) else {}

    return embeddings, labels, metadata


def get_embedding_cache_path(split_name: str, embeddings_dir: Path = EMBEDDINGS_DIR) -> Path:
    """Return canonical cache path for a split's embeddings."""
    return embeddings_dir / f"{split_name}_esm2_embeddings.npz"
