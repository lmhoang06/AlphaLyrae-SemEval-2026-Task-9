"""Sequential inference, cosine kNN voting, ID-safe cascade, and CSV export."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import default_data_collator

from .constants import LABELS
from .data import PolarizationDataset, align_by_id, validate_ids, validate_labels
from .runtime import autocast_context, resolve_runtime


@torch.inference_mode()
def extract_outputs(model, frame, tokenizer, cfg, *, key="projected"):
    """Preserve input row order. Do not use the hierarchical eval sampler here."""
    if frame.empty:
        raise ValueError("Inference requires at least one row")
    device, precision = resolve_runtime(cfg.device, cfg.inference_precision)
    dataset = PolarizationDataset(
        frame, tokenizer, task=cfg.task, labeled=False, max_length=cfg.max_length,
        pretokenize=cfg.cache_tokenization,
        cache_dir=Path(cfg.cache_dir).parent / "polar_tokens" if cfg.cache_tokenization else None,
    )
    loader = DataLoader(dataset, batch_size=cfg.eval_batch_size, shuffle=False,
                        collate_fn=default_data_collator, num_workers=cfg.num_workers)
    model.to(device).eval()
    arrays = []
    for batch in loader:
        # The original custom models ignore token_type_ids; baseline uses them.
        batch = {name: value.to(device) for name, value in batch.items()}
        with autocast_context(device, precision):
            outputs = model(**batch)
            value = outputs[key]
            if key == "logits":
                value = torch.softmax(value, dim=1) if cfg.task == 1 else torch.sigmoid(value)
        arrays.append(value.float().cpu().numpy())
    return np.concatenate(arrays, axis=0)


def knn_probabilities(query, reference, reference_labels, k=49, *, chunk_size=512):
    """Mean binary neighbor vote on already L2-normalized projected embeddings."""
    query, reference = torch.as_tensor(query, dtype=torch.float32), torch.as_tensor(reference, dtype=torch.float32)
    labels = torch.tensor(reference_labels, dtype=torch.long)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("Expected [rows, dimensions] embedding matrices with equal dimensions")
    if labels.ndim != 1 or len(labels) != len(reference) or not torch.isin(labels, torch.tensor([0, 1])).all():
        raise ValueError("Reference labels must be binary and align with reference rows")
    if k < 1 or k > len(reference):
        raise ValueError(f"k={k} must be in 1..{len(reference)}; use a smaller explicit k for smoke tests")
    if not torch.isfinite(query).all() or not torch.isfinite(reference).all() or chunk_size < 1:
        raise ValueError("Embeddings must be finite and chunk_size positive")
    result = []
    for start in range(0, len(query), chunk_size):
        similarities = query[start:start + chunk_size] @ reference.T
        indices = similarities.topk(k, dim=1).indices
        result.append(labels[indices].float().mean(dim=1).numpy())
    return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


def ensemble_probabilities(fold_probabilities):
    values = [np.asarray(value) for value in fold_probabilities]
    if not values or any(value.shape != values[0].shape for value in values):
        raise ValueError("Ensembling requires nonempty, equally shaped fold predictions")
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("Fold probabilities must be finite")
    return np.mean(values, axis=0)


def prediction_frame(ids, predictions, task):
    ids, predictions = list(map(str, ids)), np.asarray(predictions)
    if task == 1 and predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.shape != (len(ids), len(LABELS[task])) or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must match the task's row count and binary label order")
    frame = pd.DataFrame(predictions.astype(int), columns=LABELS[task])
    frame.insert(0, "id", ids)
    validate_ids(frame)
    return frame


def apply_cascade(downstream: pd.DataFrame, subtask1: pd.DataFrame, *, task: int):
    if task not in {2, 3}:
        raise ValueError("Cascade applies to subtask 2 or 3")
    validate_ids(downstream)
    validate_labels(downstream, LABELS[task])
    upstream = align_by_id(subtask1, downstream["id"])
    validate_labels(upstream, LABELS[1])
    result = downstream.copy()
    result.loc[upstream["polarization"].to_numpy() == 0, list(LABELS[task])] = 0
    return result


def export_predictions(frame, path, *, task, input_ids=None):
    validate_ids(frame)
    validate_labels(frame, LABELS[task])
    if input_ids is not None:
        frame = align_by_id(frame, input_ids)
    frame = frame[["id", *LABELS[task]]]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
