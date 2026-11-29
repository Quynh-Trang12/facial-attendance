"""Verification metrics and validation-only operating-point selection."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)


def select_threshold(labels, scores):
    far, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    frr = 1 - tpr
    # Include the reject-all decision without serializing infinity.
    thresholds[0] = np.nextafter(float(np.max(scores)), np.inf)
    index = min(range(len(thresholds)), key=lambda i: (
        round(float(far[i] + frr[i]), 12),
        round(float(abs(far[i] - frr[i])), 12),
        -float(thresholds[i]),
    ))
    return float(thresholds[index])


def roc_data(labels, scores):
    far, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {"fpr": far.tolist(), "tpr": tpr.tolist()}


def equal_error_rate(far, tpr):
    far = np.asarray(far)
    frr = 1 - np.asarray(tpr)
    difference = far - frr
    upper = int(np.flatnonzero(difference >= 0)[0])
    if difference[upper] == 0 or upper == 0:
        return float(far[upper])
    lower = upper - 1
    weight = -difference[lower] / (difference[upper] - difference[lower])
    return float(far[lower] + weight * (far[upper] - far[lower]))


def matches(scores, threshold):
    return np.asarray(scores) >= threshold


def operating_metrics(labels, scores, threshold):
    predictions = matches(scores, threshold)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "threshold": threshold,
        "genuine": int(tp + fn), "impostor": int(tn + fp),
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "far": float(fp / (tn + fp)),
        "frr": float(fn / (fn + tp)),
    }


def report_metrics(labels, scores, threshold):
    roc = roc_data(labels, scores)
    return {
        **operating_metrics(labels, scores, threshold),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "eer": equal_error_rate(roc["fpr"], roc["tpr"]),
        "roc": roc,
    }
