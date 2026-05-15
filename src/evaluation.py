"""
evaluation.py
=============
Evaluation utilities:
  - AUC-ROC, F1, Precision@K
  - Comparative table printing
  - Result dict builder
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix, roc_curve,
    average_precision_score,
)
from typing import Dict


def precision_at_k(y_true: np.ndarray, y_proba: np.ndarray, k: int) -> float:
    """Precision among the top-k highest-confidence predictions."""
    topk_idx = np.argsort(y_proba)[::-1][:k]
    return float(y_true[topk_idx].mean())


def evaluate(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    k: int           = None,
    model_name: str  = "model",
) -> Dict:
    """
    Returns a dict of evaluation metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)

    if k is None:
        k = max(1, int(y_true.sum()))   # default: predict as many as there are positives

    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = float("nan")

    try:
        ap = average_precision_score(y_true, y_proba)
    except ValueError:
        ap = float("nan")

    f1  = f1_score(y_true, y_pred, zero_division=0)
    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    pak = precision_at_k(y_true, y_proba, k)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return dict(
        model=model_name,
        auc_roc=round(auc, 4),
        avg_precision=round(ap, 4),
        f1=round(f1, 4),
        precision=round(pre, 4),
        recall=round(rec, 4),
        precision_at_k=round(pak, 4),
        k=k,
        tp=int(tp), fp=int(fp),
        tn=int(tn), fn=int(fn),
    )


def print_comparison_table(results: list) -> None:
    """Pretty-print a comparison table from a list of evaluate() dicts."""
    cols = ["model", "auc_roc", "avg_precision", "f1", "precision", "recall", "precision_at_k"]
    widths = {c: max(len(c), max(len(str(r[c])) for r in results)) for c in cols}

    header = "  ".join(c.ljust(widths[c]) for c in cols)
    sep    = "  ".join("-" * widths[c] for c in cols)
    print("\n" + "=" * len(header))
    print("EVALUATION RESULTS")
    print("=" * len(header))
    print(header)
    print(sep)
    for r in results:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print("=" * len(header) + "\n")
