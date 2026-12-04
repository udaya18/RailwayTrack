"""Evaluation metrics helper using scikit-learn."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(targets: list[int], preds: list[int], class_names: list[str]) -> dict:
    cm = confusion_matrix(targets, preds)
    report_dict = classification_report(
        targets, preds, target_names=class_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        targets, preds, target_names=class_names, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(targets, preds) * 100.0), 2),
        "precision": round(float(precision_score(targets, preds, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(targets, preds, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(targets, preds, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": {
            k: {
                "precision": round(float(v["precision"]), 4),
                "recall": round(float(v["recall"]), 4),
                "f1_score": round(float(v["f1-score"]), 4),
                "support": int(v["support"]),
            }
            for k, v in report_dict.items()
            if isinstance(v, dict)
        },
        "classification_report_text": report_text,
    }
