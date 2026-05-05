from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_auroc(scores: List[float], labels: List[int]) -> float:
    """
    Image-level AUROC. Threshold-free, which makes it the standard primary
    metric for anomaly detection benchmarks like MVTec AD.
    """
    return float(roc_auc_score(labels, scores))


def compute_average_precision(scores: List[float], labels: List[int]) -> float:
    return float(average_precision_score(labels, scores))


def find_best_threshold(scores: List[float], labels: List[int]) -> Tuple[float, float]:
    """
    Sweep ROC thresholds and return the one with the highest F1.
    Useful for setting the operational threshold after training.
    """
    _, _, thresholds = roc_curve(labels, scores)

    best_f1, best_thresh = 0.0, thresholds[0]
    for t in thresholds:
        preds = [1 if s >= t else 0 for s in scores]
        tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
        fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
        fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    return float(best_thresh), float(best_f1)


def confusion_matrix_values(
    scores: List[float], labels: List[int], threshold: float
) -> Dict[str, float]:
    preds = [1 if s >= threshold else 0 for s in scores]
    tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(preds, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / len(labels), 4),
    }
