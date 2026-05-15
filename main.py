"""
main.py
=======
Full end-to-end pipeline for:
  CSE 756 — Probabilistic Models
  Topic 12 — Influence in Social Media
  Cascade Prediction via Dynamic Bayesian Networks

Run:
    python main.py

Outputs (written to results/):
  - roc_curves.png
  - elbo_convergence.png
  - engagement_series.png
  - proba_distribution.png
  - summary_dashboard.png
  - cascade_size_distribution.png   ← NEW (simulator analysis)
  - results_summary.txt
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader        import load_dataset
from dbn_model          import CascadeDBN
from baselines          import NetInfBaseline, LogisticBaseline
from evaluation         import evaluate, print_comparison_table
from cascade_simulator  import (
    SimulatorConfig,
    DiscreteEventCascadeSimulator,
    augment_training_data,
    cascade_size_distribution,
)
from visualisation import (
    plot_roc_curves,
    plot_elbo,
    plot_engagement_series,
    plot_cascade_probability_distribution,
    plot_summary_dashboard,
)

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR    = os.path.join(os.path.dirname(__file__), "data")

TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.15

DBN_CONFIG = dict(
    sigma_z    = 1.0,
    A          = 0.9,
    cavi_iters = 30,
    lr         = 0.02,
    n_epochs   = 200,
)

SIM_CONFIG = SimulatorConfig(
    alpha             = 0.35,
    max_hops          = 8,
    max_steps         = 48,
    mean_delay_sec    = 1800.0,
    sims_per_positive = 5,
    seed              = 42,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def chronological_split(E, labels, users, activity,
                          train_f=TRAIN_FRAC, val_f=VAL_FRAC):
    last_ts = {}
    for _, row in activity.iterrows():
        for u in [row["user1"], row["user2"]]:
            ts = row["timestamp"]
            last_ts[u] = max(last_ts.get(u, 0), ts)

    user_ts = np.array([last_ts.get(u, 0) for u in users])
    order   = np.argsort(user_ts)
    n       = len(users)
    n_train = int(n * train_f)
    n_val   = int(n * val_f)

    def subset(idx):
        return E[idx], labels[idx], [users[i] for i in idx]

    return (subset(order[:n_train]),
            subset(order[n_train: n_train + n_val]),
            subset(order[n_train + n_val:]))


def plot_cascade_size_dist(sizes, out_path):
    """Plot histogram of simulated cascade sizes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    nonzero = sizes[sizes > 0]
    if len(nonzero) > 0:
        ax.hist(nonzero, bins=min(30, len(set(nonzero))),
                color="#2563EB", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Cascade Size (distinct retweeters reached)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"IC Simulator — Cascade Size Distribution\n"
        f"({len(sizes)} runs | {100*np.mean(sizes>0):.1f}% reached ≥1 node)",
        fontsize=13, fontweight="bold"
    )
    ax.axvline(np.median(nonzero) if len(nonzero) else 0,
               color="#DC2626", lw=2, linestyle="--",
               label=f"Median = {np.median(nonzero) if len(nonzero) else 0:.0f}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved: {out_path}")


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def main():
    t_start = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 1 — DATA LOADING")
    print("=" * 60)
    dataset = load_dataset(data_dir=DATA_DIR)
    E        = dataset["E"]
    labels   = dataset["labels"]
    users    = dataset["users"]
    activity = dataset["activity"]
    retweet_graph = dataset["retweet_graph"]
    bins     = dataset["bins"]
    print(f"\nUsers: {len(users):,} | Bins: {E.shape[1]} | "
          f"Positive rate: {labels.mean():.3f}")

    # ── 2. Chronological split ────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 2 — CHRONOLOGICAL SPLIT (70 / 15 / 15)")
    print("=" * 60)
    (E_tr, y_tr, u_tr), (E_va, y_va, u_va), (E_te, y_te, u_te) = \
        chronological_split(E, labels, users, activity)
    print(f"Train: {len(u_tr):,} | Val: {len(u_va):,} | Test: {len(u_te):,}")
    print(f"Train positives: {y_tr.sum()} | Val positives: {y_va.sum()} "
          f"| Test positives: {y_te.sum()}")

    # ── 3. Cascade simulator analysis ────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 3 — CASCADE SIMULATOR ANALYSIS")
    print("=" * 60)

    # Analyse spread distribution from the top positive training users
    pos_users = [u_tr[i] for i in np.where(y_tr == 1)[0][:10]]
    if not pos_users:
        pos_users = u_tr[:10]

    print(f"[SIM] Running cascade size distribution ({len(pos_users)} seed users, "
          f"20 runs each) ...")
    sizes = cascade_size_distribution(
        retweet_graph, pos_users, n_runs=20, config=SIM_CONFIG
    )
    print(f"[SIM] Cascade sizes — mean: {sizes.mean():.1f} | "
          f"median: {np.median(sizes):.0f} | "
          f"max: {sizes.max()} | "
          f"zero-size: {(sizes==0).sum()}/{len(sizes)}")

    plot_cascade_size_dist(
        sizes,
        out_path=os.path.join(RESULTS_DIR, "cascade_size_distribution.png"),
    )

    # ── 4. Data augmentation ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 4 — TRAINING DATA AUGMENTATION (IC SIMULATOR)")
    print("=" * 60)
    E_tr_aug, y_tr_aug, u_tr_aug = augment_training_data(
        E_tr, y_tr, u_tr,
        retweet_graph=retweet_graph,
        bins=bins,
        config=SIM_CONFIG,
        verbose=True,
    )

    # ── 5. Model training ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 5 — MODEL TRAINING")
    print("=" * 60)

    # DBN trained on AUGMENTED data
    print("\n[A] Dynamic Bayesian Network (CAVI) — trained on augmented data")
    dbn = CascadeDBN(**DBN_CONFIG)
    dbn.fit(E_tr_aug, y_tr_aug, u_tr_aug)
    print(f"    Average final ELBO: {dbn.average_elbo():.2f}")

    # DBN without augmentation (for comparison)
    print("\n[A2] Dynamic Bayesian Network — NO augmentation (baseline comparison)")
    dbn_raw = CascadeDBN(**DBN_CONFIG)
    dbn_raw.fit(E_tr, y_tr, u_tr)
    print(f"    Average final ELBO: {dbn_raw.average_elbo():.2f}")

    print("\n[B] NetInf-style baseline")
    netinf = NetInfBaseline()
    netinf.fit(retweet_graph, u_tr)

    print("\n[C] Logistic Regression baseline")
    logreg = LogisticBaseline()
    logreg.fit(E_tr, y_tr)

    print("\n[C2] Logistic Regression — trained on augmented data")
    logreg_aug = LogisticBaseline()
    logreg_aug.fit(E_tr_aug, y_tr_aug)

    # ── 6. Validation (threshold tuning) ─────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 6 — VALIDATION (threshold selection)")
    print("=" * 60)
    from sklearn.metrics import f1_score

    models_val = {
        "DBN+Aug":   dbn.predict_proba(E_va, u_va),
        "DBN":       dbn_raw.predict_proba(E_va, u_va),
        "NetInf":    netinf.predict_proba(u_va),
        "Logistic":  logreg.predict_proba(E_va),
        "Log+Aug":   logreg_aug.predict_proba(E_va),
    }

    best_thr = {}
    for name, proba in models_val.items():
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.05, 0.95, 0.05):
            pred = (proba >= t).astype(int)
            f1   = f1_score(y_va, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        best_thr[name] = best_t
        print(f"  {name:12s}: threshold={best_t:.2f}  val F1={best_f1:.4f}")

    # ── 7. Test evaluation ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 7 — TEST EVALUATION")
    print("=" * 60)

    k = max(1, int(y_te.sum()))

    test_probas = {
        "DBN+Aug":  dbn.predict_proba(E_te, u_te),
        "DBN":      dbn_raw.predict_proba(E_te, u_te),
        "NetInf":   netinf.predict_proba(u_te),
        "Logistic": logreg.predict_proba(E_te),
        "Log+Aug":  logreg_aug.predict_proba(E_te),
    }

    results = []
    for name, proba in test_probas.items():
        r = evaluate(y_te, proba, threshold=best_thr[name], k=k, model_name=name)
        results.append(r)

    print_comparison_table(results)

    # ── 8. Visualisations ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 8 — GENERATING PLOTS")
    print("=" * 60)

    # ROC: show DBN+Aug, DBN, NetInf, Logistic for clarity
    roc_probas = {k: v for k, v in test_probas.items()
                  if k in ("DBN+Aug", "DBN", "NetInf", "Logistic")}
    roc_results = [r for r in results if r["model"] in roc_probas]

    plot_roc_curves(
        y_te, roc_probas, roc_results,
        out_path=os.path.join(RESULTS_DIR, "roc_curves.png"),
    )

    if dbn.elbo_curves_:
        plot_elbo(
            dbn.elbo_curves_,
            out_path=os.path.join(RESULTS_DIR, "elbo_convergence.png"),
        )

    u0 = u_te[0]
    if u0 in dbn.mu_:
        plot_engagement_series(
            E_te[0], dbn.mu_[u0], user_idx=0, bins=bins,
            out_path=os.path.join(RESULTS_DIR, "engagement_series.png"),
        )

    plot_cascade_probability_distribution(
        roc_probas, y_te,
        out_path=os.path.join(RESULTS_DIR, "proba_distribution.png"),
    )

    plot_summary_dashboard(
        [r for r in results if r["model"] in ("DBN+Aug", "DBN", "NetInf", "Logistic")],
        out_path=os.path.join(RESULTS_DIR, "summary_dashboard.png"),
    )

    # ── 9. Save text summary ─────────────────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("CSE 756 — Probabilistic Models\n")
        f.write("Topic 12 — Influence in Social Media\n")
        f.write("Cascade Prediction via Dynamic Bayesian Networks\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Users: {len(users):,}  |  Bins: {E.shape[1]}  |  "
                f"Positive rate: {labels.mean():.4f}\n\n")
        f.write("SIMULATOR STATS\n")
        f.write(f"  Cascade sizes — mean={sizes.mean():.1f}, "
                f"median={np.median(sizes):.0f}, max={sizes.max()}\n")
        f.write(f"  Augmented train set: {len(y_tr_aug)} samples "
                f"({100*y_tr_aug.mean():.1f}% positive)\n\n")
        f.write("TEST SET RESULTS\n" + "-" * 40 + "\n")
        for r in results:
            f.write(f"\nModel: {r['model']}\n")
            for key, val in r.items():
                if key != "model":
                    f.write(f"  {key:<20}: {val}\n")
        f.write(f"\nTotal elapsed: {time.time()-t_start:.1f}s\n")

    print(f"\n[DONE] Results in: {RESULTS_DIR}/")
    print(f"       Elapsed: {time.time()-t_start:.1f}s\n")


if __name__ == "__main__":
    main()
