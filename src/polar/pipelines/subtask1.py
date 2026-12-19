"""Subtask 1 fold training, reference embeddings, kNN ensemble, and dev oracle."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from ..artifacts import file_record, save_array, sha256, write_json
from ..data import align_by_id, read_csv, validate_labels
from ..inference import ensemble_probabilities, export_predictions, extract_outputs, knn_probabilities, prediction_frame
from ..metrics import classification_metrics, oracle_binary_threshold
from ..models import checkpoint_file
from ._common import (checked_training_data, inference_signature, load_fold_model,
                      release_model, tokenizer_for, train)


def train_folds(cfg):
    if cfg.task != 1:
        raise ValueError("Subtask 1 config required")
    return train(cfg)


def _fold_embeddings(cfg, input_csv):
    frame = read_csv(input_csv)
    train_frame, folds = checked_training_data(cfg)
    tokenizer = tokenizer_for(cfg)
    signature = inference_signature(cfg, tokenizer)
    outputs = []
    for number in cfg.fold_numbers:
        model = load_fold_model(cfg, number)
        indices = folds[number - 1][0]
        reference_frame = train_frame.iloc[indices]
        labels = reference_frame["polarization"].to_numpy(dtype=int)
        checkpoint = checkpoint_file(cfg.checkpoint_path(number))
        metadata = {
            "fold": number, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "model_name": cfg.model_name, "preprocessing": signature, "embedding": "projected",
            "reference_ids": reference_frame["id"].tolist(), "reference_labels": labels.tolist(),
            "training_data": file_record(cfg.csv_path("train")),
        }
        cache = Path(cfg.output_dir) / "references" / f"fold_{number}.npz"
        cache_meta = cache.with_suffix(".json")
        if cache.is_file() and cache_meta.is_file() and json.loads(cache_meta.read_text()) == metadata:
            with np.load(cache, allow_pickle=False) as saved:
                if saved["ids"].tolist() != metadata["reference_ids"] or not np.array_equal(saved["labels"], labels):
                    raise ValueError("Cached reference IDs/labels differ from metadata")
                reference = saved["embeddings"]
        else:
            reference = extract_outputs(model, reference_frame, tokenizer, cfg)
            save_array(cache, ids=reference_frame["id"], embeddings=reference, labels=labels)
            write_json(cache_meta, metadata)
        query = extract_outputs(model, frame, tokenizer, cfg)
        save_array(Path(cfg.output_dir) / "embeddings" / f"{Path(input_csv).parent.name}.fold_{number}.npz",
                   ids=frame["id"], embeddings=query)
        outputs.append((query, reference, labels))
        release_model(model)
        del model
    return frame, outputs


def probabilities(cfg, input_csv, *, k=None):
    if cfg.task != 1:
        raise ValueError("Subtask 1 config required")
    if cfg.loss == "cross_entropy":
        frame = read_csv(input_csv)
        tokenizer = tokenizer_for(cfg)
        folds = []
        for number in cfg.fold_numbers:
            model = load_fold_model(cfg, number)
            folds.append(extract_outputs(model, frame, tokenizer, cfg, key="logits")[:, 1])
            release_model(model)
            del model
        return frame, ensemble_probabilities(folds)
    frame, embeddings = _fold_embeddings(cfg, input_csv)
    values = [knn_probabilities(query, reference, labels, cfg.knn_k if k is None else k)
              for query, reference, labels in embeddings]
    return frame, ensemble_probabilities(values)


def predict(cfg, input_csv, *, output_csv=None, k=None, threshold=None):
    """Submission mode uses the fixed k=49, threshold=0.4 from the final notebook."""
    if cfg.protocol != "submission":
        raise ValueError("Use evaluate_oracle for an oracle_dev config")
    frame, values = probabilities(cfg, input_csv, k=k)
    threshold = cfg.threshold if threshold is None else threshold
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    result = prediction_frame(frame["id"], values >= threshold, task=1)
    artifact = Path(cfg.output_dir) / "predictions" / Path(input_csv).parent.name
    save_array(artifact / "probabilities.npz", ids=frame["id"], probabilities=values)
    write_json(artifact / "prediction.json", {
        "protocol": "submission", "input": file_record(input_csv), "folds": cfg.fold_numbers,
        "partial_ensemble": len(cfg.fold_numbers) != cfg.folds, "threshold": threshold,
        "k": cfg.knn_k if k is None else k, "result_kind": "checkpoint_evaluation",
    })
    export_predictions(result, output_csv or artifact / "pred_zho.csv", task=1, input_ids=frame["id"])
    return result


def evaluate(cfg, predictions, gold_csv):
    """Score all input IDs with fixed predictions; never fit a threshold here."""
    if cfg.task != 1:
        raise ValueError("Subtask 1 config required")
    gold = read_csv(gold_csv, task=1, labeled=True)
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions, dtype={"id": str})
    aligned = align_by_id(predictions, gold["id"])
    validate_labels(aligned, cfg.labels)
    report = {"protocol": "end_to_end", "rows": len(gold), "input": file_record(gold_csv),
              "metrics": classification_metrics(gold["polarization"], aligned["polarization"])}
    write_json(Path(cfg.output_dir) / "predictions" / Path(gold_csv).parent.name / "metrics.json", report)
    return report


def evaluate_oracle(cfg, input_csv=None):
    """Search the exact legacy k grid and >= thresholds on evaluated dev labels."""
    if cfg.task != 1:
        raise ValueError("Subtask 1 config required")
    input_csv = input_csv or cfg.csv_path("dev")
    if cfg.loss == "cross_entropy":
        frame, values = probabilities(cfg, input_csv)
        validate_labels(frame, cfg.labels)
        best_threshold, _ = oracle_binary_threshold(values, frame["polarization"].to_numpy())
        best_k = None
    else:
        frame, embeddings = _fold_embeddings(cfg, input_csv)
        validate_labels(frame, cfg.labels)
        best_score, best_k, best_threshold, values = 0.0, 3, 0.5, None
        for k in (int(value) for value in np.linspace(3, 61, 19)):
            candidate = ensemble_probabilities([knn_probabilities(q, r, y, k) for q, r, y in embeddings])
            threshold, score = oracle_binary_threshold(candidate, frame["polarization"].to_numpy())
            if score > best_score:
                best_score, best_k, best_threshold, values = score, k, threshold, candidate
        if values is None:
            values = ensemble_probabilities([knn_probabilities(q, r, y, best_k) for q, r, y in embeddings])
    result = prediction_frame(frame["id"], values >= best_threshold, task=1)
    report = {
        "protocol": "oracle_dev", "threshold_source": "evaluated_labels", "k": best_k,
        "threshold": best_threshold, "folds": cfg.fold_numbers, "input": file_record(input_csv),
        "metrics": classification_metrics(frame["polarization"], result["polarization"]),
    }
    output = Path(cfg.output_dir) / "oracle_dev"
    write_json(output / "metrics.json", report)
    save_array(output / "probabilities.npz", ids=frame["id"], probabilities=values)
    export_predictions(result, output / "pred_zho.csv", task=1)
    return report
