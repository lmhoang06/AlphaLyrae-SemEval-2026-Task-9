"""Keep checkpoint selection, OOF calibration, and dev oracle protocols distinct."""

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score


def classification_metrics(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.shape != predictions.shape or not labels.size:
        raise ValueError("Nonempty labels and predictions must have matching shapes")
    return {
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "accuracy_exact": float(np.all(labels == predictions, axis=1).mean() if labels.ndim == 2 else (labels == predictions).mean()),
    }


def _validate_calibration(probabilities, labels):
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    if probabilities.ndim != 2 or probabilities.shape != labels.shape or not probabilities.size:
        raise ValueError("Calibration requires matching nonempty [rows, labels] arrays")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be finite values in [0, 1]")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Calibration labels must be binary")
    return probabilities, labels


def _threshold_scores(probabilities, labels, grid, *, strict=False):
    """Compute all grid confusion counts once, retaining sklearn's exact rules.

    Compare one scalar threshold at a time so NumPy's scalar dtype promotion is
    identical to the source. Macro scores include only classes observed in gold
    or predictions, as sklearn does when labels=None (including one-class data).
    """
    predicted = np.stack([probabilities > threshold if strict else probabilities >= threshold for threshold in grid], axis=-1)
    positive = labels.astype(bool)[..., None]
    tp = np.count_nonzero(predicted & positive, axis=0).astype(np.float64)
    pred_pos = np.count_nonzero(predicted, axis=0).astype(np.float64)
    true_pos = np.count_nonzero(positive, axis=0).astype(np.float64)
    true_neg, pred_neg = len(labels) - true_pos, len(labels) - pred_pos
    tn = len(labels) - true_pos - pred_pos + tp

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)

    f1_pos = divide(2 * tp, true_pos + pred_pos)
    precision_pos, recall_pos = divide(tp, pred_pos), divide(tp, true_pos)
    f1_neg = divide(2 * tn, true_neg + pred_neg)
    precision_neg, recall_neg = divide(tn, pred_neg), divide(tn, true_neg)
    observed = ((true_pos + pred_pos) > 0).astype(int) + ((true_neg + pred_neg) > 0).astype(int)
    return f1_pos, (f1_neg + f1_pos) / observed, (precision_neg + precision_pos) / observed, (recall_neg + recall_pos) / observed


def selection_thresholds(probabilities, labels):
    """Checkpoint selection: binary F1, strict >, first strict improvement."""
    probabilities, labels = _validate_calibration(probabilities, labels)
    grid = np.linspace(0.1, 0.9, 81)
    scores = _threshold_scores(probabilities, labels, grid, strict=True)[0]
    thresholds = []
    for column in range(labels.shape[1]):
        best_f1, best_threshold = 0.0, 0.5
        for index, threshold in enumerate(grid):
            score = scores[column, index]
            if score > best_f1:
                best_f1, best_threshold = score, threshold
        thresholds.append(float(best_threshold))
    return np.asarray(thresholds)


def calibrate_thresholds(probabilities, labels, *, source="oof"):
    """Legacy final rule: minimize macro |P-R|; break ties by macro F1.

    `oracle_dev` uses the evaluated dev labels and must never be reported as OOF
    or end-to-end performance. It uses a different grid from final submission.
    """
    if source not in {"oof", "oracle_dev"}:
        raise ValueError("source must be oof or oracle_dev")
    probabilities, labels = _validate_calibration(probabilities, labels)
    grid = np.linspace(0.1, 0.9, 81) if source == "oof" else np.linspace(0.01, 0.99, 99)
    _, scores, precisions, recalls = _threshold_scores(probabilities, labels, grid)
    thresholds = []
    for column in range(labels.shape[1]):
        best_f1, best_threshold, best_diff = 0.0, 0.5, 1.0
        for index, threshold in enumerate(grid):
            score = scores[column, index]
            precision, recall = precisions[column, index], recalls[column, index]
            diff = abs(precision - recall)
            if diff < best_diff or (diff == best_diff and score > best_f1):
                best_diff, best_f1, best_threshold = diff, score, threshold
        thresholds.append(float(best_threshold))
    return np.asarray(thresholds)


def multilabel_selection_metrics(prediction, *, label_names):
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
    probabilities = torch.sigmoid(torch.as_tensor(logits)).numpy()
    labels = prediction.label_ids.astype(int)
    thresholds = selection_thresholds(probabilities, labels)
    predictions = (probabilities > thresholds).astype(int)
    metrics = classification_metrics(labels, predictions)
    for name, score, threshold in zip(label_names, f1_score(labels, predictions, average=None, zero_division=0), thresholds):
        name = name.replace("/", "_")
        metrics[f"f1_{name}"] = float(score)
        metrics[f"threshold_{name}"] = float(threshold)
    return metrics


def precision_at_one(embeddings, labels):
    # Use the same FAISS-backed implementation, including lone-class and self
    # exclusion handling. Duplicate embeddings retain the source tie behavior.
    from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator

    calculator = AccuracyCalculator(include=("precision_at_1",), device=torch.device("cpu"))
    values = calculator.get_accuracy(embeddings, labels, embeddings, labels, ref_includes_query=True)
    return float(values["precision_at_1"])


def metric_selection_metrics(prediction, *, embedding="embeddings"):
    index = 1 if embedding == "embeddings" else 0
    return {"precision_at_1": precision_at_one(prediction.predictions[index], prediction.label_ids)}


def oracle_binary_threshold(probabilities, labels):
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    if probabilities.shape != labels.shape or probabilities.ndim != 1 or not len(labels):
        raise ValueError("Expected matching nonempty binary arrays")
    probabilities, labels = _validate_calibration(probabilities[:, None], labels[:, None])
    grid = np.linspace(0.01, 0.99, 99)
    scores = _threshold_scores(probabilities, labels, grid)[1][0]
    best_f1, best_threshold = 0.0, 0.5
    for threshold, score in zip(grid, scores):
        if score > best_f1:
            best_f1, best_threshold = score, threshold
    return float(best_threshold), float(best_f1)
