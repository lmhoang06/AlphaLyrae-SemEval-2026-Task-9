"""Validated POLAR CSVs, separate sampler targets, and legacy-compatible folds."""

from pathlib import Path
from copy import copy
from importlib.metadata import version
import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from torch.utils.data import Dataset

from .constants import LABELS, SUBTASK2_COLUMNS


def validate_ids(frame: pd.DataFrame):
    if "id" not in frame or frame["id"].isna().any() or frame["id"].astype(str).str.strip().eq("").any():
        raise ValueError("Each row must have a nonempty id")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError("Duplicate IDs are not allowed")


def read_csv(path: str | Path, *, task: int | None = None, labeled: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": str})
    validate_ids(frame)
    if frame.empty or "text" not in frame or frame["text"].isna().any():
        raise ValueError("Input must contain rows with nonmissing text")
    frame["text"] = frame["text"].astype(str)
    if labeled:
        if task not in LABELS:
            raise ValueError("Provide task for a labeled CSV")
        validate_labels(frame, LABELS[task])
    return frame.reset_index(drop=True)


def validate_labels(frame: pd.DataFrame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing label columns: {sorted(missing)}")
    if not frame[list(columns)].isin([0, 1]).all().all():
        raise ValueError("Labels must be complete binary values (0 or 1)")


def align_by_id(frame: pd.DataFrame, ids) -> pd.DataFrame:
    """Require exactly the same ID set, then restore the requested order."""
    validate_ids(frame)
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids) or set(frame["id"].astype(str)) != set(ids):
        raise ValueError("ID sets must match exactly, without duplicates or missing rows")
    return frame.assign(id=frame["id"].astype(str)).set_index("id").loc[ids].reset_index()


def merge_labels(frame: pd.DataFrame, labels: pd.DataFrame, columns) -> pd.DataFrame:
    """Support separate legacy task tables using an ID join, never row position."""
    aligned = align_by_id(labels, frame["id"])
    validate_labels(aligned, columns)
    result = frame.copy()
    for column in columns:
        result[column] = aligned[column].to_numpy()
    return result


def proxy_targets(frame: pd.DataFrame) -> np.ndarray:
    validate_labels(frame, ("polarization", *SUBTASK2_COLUMNS))
    target = np.where(frame["polarization"].to_numpy() == 0, 0, 5)
    # Assign low priorities first; later assignments take precedence.
    for column, value in (("other", 5), ("political", 1), ("racial/ethnic", 2), ("religious", 3), ("gender/sexual", 4)):
        target[(frame["polarization"].to_numpy() == 1) & (frame[column].to_numpy() == 1)] = value
    return target.astype(np.int64)


def training_frame(frame: pd.DataFrame, task: int) -> pd.DataFrame:
    validate_labels(frame, LABELS[task])
    if task == 1:
        validate_labels(frame, SUBTASK2_COLUMNS)
        return frame.copy().reset_index(drop=True)
    # This is the notebook's task-specific positive-label filter.
    return frame.loc[frame[list(LABELS[task])].sum(axis=1) > 0].reset_index(drop=True)


def make_folds(frame: pd.DataFrame, task: int, folds: int = 5, seed: int = 42):
    if len(frame) < folds:
        raise ValueError("Not enough training rows for the requested folds")
    if task == 1:
        targets = np.column_stack((proxy_targets(frame), frame[list(SUBTASK2_COLUMNS)].to_numpy()))
    else:
        validate_labels(frame, LABELS[task])
        targets = frame[list(LABELS[task])].to_numpy()
    splitter = MultilabelStratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(frame, targets))


def tokenize_texts(texts, tokenizer, max_length=96, *, cache_dir=None):
    """Encode each text once with the original tokenizer, then reuse CPU tensors.

    The disk key includes every text, its order, tokenizer vocabulary/options,
    and truncation length. No fast-tokenizer substitution or padding change.
    """
    signature = {
        "format": 1, "texts": texts, "max_length": max_length,
        "transformers_version": version("transformers"),
        "tokenizer_class": type(tokenizer).__name__, "vocab": tokenizer.get_vocab(),
        "special_tokens": tokenizer.special_tokens_map,
        "options": {key: value for key, value in tokenizer.init_kwargs.items() if key != "name_or_path"},
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    path = Path(cache_dir) / f"{digest}.npz" if cache_dir is not None else None
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != digest:
                raise ValueError("Token cache signature mismatch")
            arrays = {key: saved[key] for key in saved.files if key != "signature"}
        if (not arrays or any(value.shape != (len(texts), max_length) or value.dtype != np.int64 for value in arrays.values())
                or "input_ids" not in arrays or "attention_mask" not in arrays):
            raise ValueError("Invalid token cache shape/dtype")
        return {key: torch.from_numpy(value) for key, value in arrays.items()}
    pieces = {}
    for start in range(0, len(texts), 256):
        encoded = tokenizer(texts[start:start + 256], truncation=True, padding="max_length",
                            max_length=max_length, return_tensors="pt")
        for key, value in encoded.items():
            pieces.setdefault(key, []).append(value)
    tensors = {key: torch.cat(values) for key, values in pieces.items()}
    if not tensors:
        raise ValueError("Cannot tokenize an empty dataset")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A completed cache appears atomically, including concurrent invocations.
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, signature=np.asarray(digest), **{k: v.numpy() for k, v in tensors.items()})
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    return tensors


class PolarizationDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, *, task: int = 1, labeled: bool = True,
                 max_length: int = 96, pretokenize: bool = True, cache_dir=None):
        validate_ids(frame)
        self.texts = frame["text"].astype(str).tolist()
        self.ids = frame["id"].astype(str).tolist()
        self.tokenizer, self.max_length, self.task = tokenizer, max_length, task
        self.labels = None
        self.sampler_labels = None
        self._label_tensor = None
        self._encodings = tokenize_texts(self.texts, tokenizer, max_length, cache_dir=cache_dir) if pretokenize else None
        if labeled:
            validate_labels(frame, LABELS[task])
            self.labels = frame[list(LABELS[task])].to_numpy(dtype=np.int64)
            if task == 1:
                self.labels = self.labels[:, 0]
                self.sampler_labels = proxy_targets(frame)
            self._label_tensor = torch.tensor(self.labels, dtype=torch.long if task == 1 else torch.float32)

    def select(self, indices):
        """Reuse a full training encoding for all fold subsets in exact ID order."""
        indices = np.asarray(indices, dtype=np.int64)
        result = copy(self)
        result.texts = [self.texts[i] for i in indices]
        result.ids = [self.ids[i] for i in indices]
        if self.labels is not None:
            result.labels = self.labels[indices]
            result._label_tensor = self._label_tensor[indices]
        if self.sampler_labels is not None:
            result.sampler_labels = self.sampler_labels[indices]
        if self._encodings is not None:
            result._encodings = {key: value[indices] for key, value in self._encodings.items()}
        return result

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        if self._encodings is None:
            encoding = self.tokenizer(
                self.texts[index], truncation=True, padding="max_length",
                max_length=self.max_length, return_tensors="pt",
            )
            item = {key: value.squeeze(0) for key, value in encoding.items()}
        else:
            item = {key: value[index] for key, value in self._encodings.items()}
        if self._label_tensor is not None:
            item["labels"] = self._label_tensor[index]
        # IDs stay in self.ids: strings must not enter the tensor collator/model.
        return item
