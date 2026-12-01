"""Shared metric reporting for the reproduction.

Every number reported is measured from a held-out test set by the code
that writes it. Nothing here copies the paper's numbers.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def summarize(y_true, y_score, threshold=0.5):
    """Accuracy, precision/recall/F1 per class, ROC-AUC, confusion matrix.

    y_score is a predicted probability (or, for the paper's literal relu /
    linear-output networks, the raw model output used as a score).
    Confusion matrix is [[TN, FP], [FN, TP]] with 1 = tumour_confirmed.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    precision = precision_score(y_true, y_pred, labels=[0, 1],
                                average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=[0, 1],
                          average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=[0, 1],
                  average=None, zero_division=0)
    return {
        "n_test": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_0": round(float(precision[0]), 4),
        "recall_0": round(float(recall[0]), 4),
        "f1_0": round(float(f1[0]), 4),
        "precision_1": round(float(precision[1]), 4),
        "recall_1": round(float(recall[1]), 4),
        "f1_1": round(float(f1[1]), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro",
                                         zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=[0, 1]).tolist(),
    }


def majority_baseline_accuracy(y_true):
    """Accuracy of always predicting 1 (tumour_confirmed)."""
    y_true = np.asarray(y_true)
    return round(float((y_true == 1).mean()), 4)
