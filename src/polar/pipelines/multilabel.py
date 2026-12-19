"""Shared Subtask 2/3 pipeline: transfer, OOF calibration, ensemble, and cascade."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from ..artifacts import file_record, save_array, sha256, write_json
from ..data import align_by_id, read_csv, training_frame, validate_labels
from ..inference import apply_cascade, ensemble_probabilities, export_predictions, extract_outputs, prediction_frame
from ..metrics import calibrate_thresholds, classification_metrics
from ._common import (checked_training_data, checkpoint_fingerprints, collect_oof_predictions,
                      load_fold_model, inference_signature, release_model, tokenizer_for, train)


def _check_task(cfg):
    if cfg.task not in {2, 3}:
        raise ValueError("Subtask 2 or 3 config required")


def train_folds(cfg):
    _check_task(cfg)
    return train(cfg)


def collect_oof(cfg):
    """Load existing fold checkpoints and rebuild OOF arrays without training."""
    _check_task(cfg)
    frame, folds = checked_training_data(cfg)
    return collect_oof_predictions(cfg, frame, folds, tokenizer_for(cfg))


def calibrate(cfg, *, oof_path=None, allow_partial=False):
    """Final calibration uses only held-out training-fold predictions, never dev."""
    _check_task(cfg)
    path = Path(oof_path or Path(cfg.output_dir) / "oof.npz")
    if not path.exists():
        if oof_path is not None:
            raise FileNotFoundError(path)
        collect_oof(cfg)
    frame, _ = checked_training_data(cfg)
    provenance = json.loads(path.with_suffix(".json").read_text())
    if (provenance["source"] != "held_out_training_folds" or provenance["task"] != cfg.task
            or provenance["labels"] != list(cfg.labels) or provenance["folds"] != cfg.fold_numbers
            or provenance["oof_sha256"] != sha256(path)
            or provenance["checkpoints"] != checkpoint_fingerprints(cfg)
            or provenance["training_data"]["sha256"] != sha256(cfg.csv_path("train"))
            or provenance["preprocessing"] != inference_signature(cfg)):
        raise ValueError("OOF provenance differs from the configured checkpoints/data/preprocessing; rebuild with collect_oof")
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != frame["id"].tolist() or not np.array_equal(data["labels"], frame[list(cfg.labels)].to_numpy()):
            raise ValueError("OOF IDs/labels do not match the configured training dataset")
        values, labels = data["probabilities"], data["labels"]
    covered = np.isfinite(values).all(axis=1)
    if not covered.all() and not allow_partial:
        raise ValueError("OOF coverage is incomplete. Full calibration requires all folds; allow_partial is for smoke tests")
    if not covered.any():
        raise ValueError("No OOF predictions available")
    thresholds = calibrate_thresholds(values[covered], labels[covered], source="oof")
    record = {
        "task": cfg.task, "labels": list(cfg.labels), "source": "oof", "thresholds": thresholds.tolist(),
        "comparison": ">=", "objective": "min_macro_precision_recall_gap_then_macro_f1",
        "grid": [0.1, 0.9, 81], "partial": not bool(covered.all()),
        "calibration_ids": frame.loc[covered, "id"].tolist(), "oof": file_record(path),
        "training_data": file_record(cfg.csv_path("train")), "folds": cfg.fold_numbers,
        "checkpoints": checkpoint_fingerprints(cfg), "preprocessing": provenance["preprocessing"],
    }
    write_json(Path(cfg.output_dir) / "thresholds.json", record)
    return record


def probabilities(cfg, input_csv, *, gold_positive_only=False):
    _check_task(cfg)
    frame = read_csv(input_csv, task=cfg.task, labeled=gold_positive_only)
    if gold_positive_only:
        frame = training_frame(frame, cfg.task)
    tokenizer = tokenizer_for(cfg)
    values = []
    for number in cfg.fold_numbers:
        model = load_fold_model(cfg, number)
        values.append(extract_outputs(model, frame, tokenizer, cfg, key="logits"))
        release_model(model)
        del model
    return frame, ensemble_probabilities(values)


def predict(cfg, input_csv, *, subtask1_predictions, thresholds_path=None, output_csv=None, allow_partial=False):
    _check_task(cfg)
    if cfg.protocol != "submission":
        raise ValueError("Use evaluate_oracle for an oracle_dev config")
    path = Path(thresholds_path or Path(cfg.output_dir) / "thresholds.json")
    record = json.loads(path.read_text())
    if record["source"] != "oof" or record["task"] != cfg.task or record["labels"] != list(cfg.labels):
        raise ValueError("Submission requires OOF thresholds for the same task/label order")
    if record["partial"] and not allow_partial:
        raise ValueError("Partial OOF calibration is only usable with explicit allow_partial for smoke tests")
    if (record.get("checkpoints") != checkpoint_fingerprints(cfg)
            or record.get("preprocessing") != inference_signature(cfg)
            or record["training_data"]["sha256"] != sha256(cfg.csv_path("train"))):
        raise ValueError("Thresholds were calibrated with different fold checkpoints/data/preprocessing")
    frame, values = probabilities(cfg, input_csv)
    thresholds = np.asarray(record["thresholds"])
    if (thresholds.shape != (len(cfg.labels),) or not np.isfinite(thresholds).all()
            or np.any((thresholds < 0) | (thresholds > 1))):
        raise ValueError("Invalid threshold vector")
    result = prediction_frame(frame["id"], values >= thresholds, task=cfg.task)
    upstream = pd.read_csv(subtask1_predictions, dtype={"id": str}) if isinstance(subtask1_predictions, (str, Path)) else subtask1_predictions
    result = apply_cascade(result, upstream, task=cfg.task)
    artifact = Path(cfg.output_dir) / "predictions" / Path(input_csv).parent.name
    save_array(artifact / "probabilities.npz", ids=frame["id"], probabilities=values)
    write_json(artifact / "prediction.json", {
        "protocol": "end_to_end", "thresholds": record, "input": file_record(input_csv),
        "folds": cfg.fold_numbers, "partial_ensemble": len(cfg.fold_numbers) != cfg.folds,
        "subtask1_predictions": align_by_id(upstream, frame["id"])[["id", "polarization"]].to_dict("records"),
    })
    export_predictions(result, output_csv or artifact / "pred_zho.csv", task=cfg.task, input_ids=frame["id"])
    return result


def evaluate(cfg, predictions, gold_csv):
    """End-to-end metrics require every official row, joined by ID."""
    _check_task(cfg)
    gold = read_csv(gold_csv, task=cfg.task, labeled=True)
    if isinstance(predictions, (str, Path)):
        predictions = pd.read_csv(predictions, dtype={"id": str})
    aligned = align_by_id(predictions, gold["id"])
    validate_labels(aligned, cfg.labels)
    report = {"protocol": "end_to_end", "rows": len(gold), "input": file_record(gold_csv),
              "metrics": classification_metrics(gold[list(cfg.labels)], aligned[list(cfg.labels)])}
    write_json(Path(cfg.output_dir) / "predictions" / Path(gold_csv).parent.name / "metrics.json", report)
    return report


def evaluate_oracle(cfg, input_csv=None):
    """Ablation protocol: task-positive dev rows, dev oracle thresholds, no gate."""
    input_csv = input_csv or cfg.csv_path("dev")
    frame, values = probabilities(cfg, input_csv, gold_positive_only=True)
    labels = frame[list(cfg.labels)].to_numpy()
    thresholds = calibrate_thresholds(values, labels, source="oracle_dev")
    result = prediction_frame(frame["id"], values >= thresholds, task=cfg.task)
    report = {
        "protocol": "oracle_dev", "threshold_source": "evaluated_labels", "subset": "task_positive_gold",
        "cascade": False, "rows": len(frame), "folds": cfg.fold_numbers, "input": file_record(input_csv),
        "thresholds": thresholds.tolist(), "labels": list(cfg.labels),
        "metrics": classification_metrics(labels, result[list(cfg.labels)]),
    }
    output = Path(cfg.output_dir) / "oracle_dev"
    write_json(output / "metrics.json", report)
    save_array(output / "probabilities.npz", ids=frame["id"], probabilities=values)
    export_predictions(result, output / "pred_zho.csv", task=cfg.task)
    return report
