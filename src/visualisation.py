"""
visualisation.py
================
Plots:
  1. ROC curves – all three models
  2. ELBO convergence curve
  3. Engagement time series for a sample user
  4. Cascade probability distribution
  5. Confusion matrices side-by-side
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve
from typing import Dict, List, Optional
import os

COLORS = {
    "DBN+Aug":  "#1D4ED8",
    "DBN":      "#2563EB",
    "NetInf":   "#DC2626",
    "Logistic": "#16A34A",
    "Log+Aug":  "#15803D",
}
_COLOR_CYCLE = ["#2563EB","#DC2626","#16A34A","#D97706","#7C3AED","#0891B2"]

def _savefig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved: {path}")


def plot_roc_curves(
    y_true: np.ndarray,
    probas: Dict[str, np.ndarray],
    results: List[Dict],
    out_path: str = "results/roc_curves.png",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")

    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = next((r["auc_roc"] for r in results if r["model"] == name), "?")
        ax.plot(fpr, tpr, lw=2, color=COLORS.get(name, "gray"),
                label=f"{name} (AUC={auc})")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Cascade Prediction", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    _savefig(fig, out_path)


def plot_elbo(
    elbo_curves: Dict[int, List[float]],
    out_path: str = "results/elbo_convergence.png",
    n_sample: int = 5,
) -> None:
    """Plot ELBO convergence for a sample of users."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sampled = list(elbo_curves.items())[:n_sample]
    for i, (uid, curve) in enumerate(sampled):
        ax.plot(curve, lw=2, label=f"User {uid}", alpha=0.8)

    ax.set_xlabel("CAVI Iteration", fontsize=12)
    ax.set_ylabel("ELBO", fontsize=12)
    ax.set_title("ELBO Convergence (sample users)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    _savefig(fig, out_path)


def plot_engagement_series(
    E: np.ndarray,
    mu: np.ndarray,
    user_idx: int,
    bins: np.ndarray,
    out_path: str = "results/engagement_series.png",
) -> None:
    """Observed engagement vs. inferred latent influence for one user."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.bar(range(len(E)), E, color="#2563EB", alpha=0.7, width=0.8)
    ax1.set_ylabel("Engagement E_t", fontsize=11)
    ax1.set_title(f"User index {user_idx} — Observed Engagement", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    ax2.plot(mu, color="#DC2626", lw=2)
    ax2.fill_between(range(len(mu)), mu - 1, mu + 1, alpha=0.2, color="#DC2626")
    ax2.set_xlabel("Time bin (15-min)", fontsize=11)
    ax2.set_ylabel("Latent Z_t (posterior mean)", fontsize=11)
    ax2.set_title("Inferred Latent Influence Z_t", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    _savefig(fig, out_path)


def plot_cascade_probability_distribution(
    probas: Dict[str, np.ndarray],
    y_true: np.ndarray,
    out_path: str = "results/proba_distribution.png",
) -> None:
    """Histogram of predicted cascade probabilities split by true label."""
    n_models = len(probas)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, proba) in zip(axes, probas.items()):
        neg = proba[y_true == 0]
        pos = proba[y_true == 1]
        n_bins = min(30, max(5, len(neg)//5))
        if len(neg) > 0:
            ax.hist(neg, bins=n_bins, alpha=0.6, label="No cascade",
                    color="#DC2626", density=len(neg)>1)
        if len(pos) > 0:
            ax.hist(pos, bins=max(5,min(n_bins,len(pos))), alpha=0.6, label="Cascade",
                    color="#2563EB", density=len(pos)>1)
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted P(cascade)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Cascade Probability Distributions by True Label",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _savefig(fig, out_path)


def plot_summary_dashboard(
    results: List[Dict],
    out_path: str = "results/summary_dashboard.png",
) -> None:
    """Bar chart of key metrics across all models."""
    metrics = ["auc_roc", "f1", "precision", "recall", "avg_precision"]
    labels  = [m.replace("_", "\n") for m in metrics]
    models  = [r["model"] for r in results]

    x = np.arange(len(metrics))
    width = 0.25
    n = len(models)
    offsets = np.linspace(-(n - 1) / 2 * width, (n - 1) / 2 * width, n)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (result, offset) in enumerate(zip(results, offsets)):
        vals = [result[m] for m in metrics]
        bars = ax.bar(x + offset, vals, width, label=result["model"],
                      color=_COLOR_CYCLE[i % len(_COLOR_CYCLE)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Cascade Prediction", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    _savefig(fig, out_path)
