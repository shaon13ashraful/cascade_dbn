# Cascade Prediction via Dynamic Bayesian Networks
### CSE 756 — Probabilistic Models | Topic 12 — Influence in Social Media | BRAC University

---

## Overview

This project implements a **Dynamic Bayesian Network (DBN)** for predicting information cascades on Twitter, using the **SNAP Higgs Twitter Dataset**. It addresses the core limitation of deterministic methods like NetInf: they produce point estimates with no uncertainty quantification. This DBN models cascade onset *probabilistically*, computing P(cascade | early engagement signals).

---

## Project Structure

```
cascade_dbn/
├── main.py                  ← Full pipeline runner
├── src/
│   ├── data_loader.py       ← Data ingestion, feature engineering, cascade labels
│   ├── dbn_model.py         ← DBN + CAVI variational inference
│   ├── baselines.py         ← NetInf-style + Logistic Regression baselines
│   ├── evaluation.py        ← AUC-ROC, F1, Precision@K
│   └── visualisation.py     ← All plots (ROC, ELBO, engagement, dashboard)
├── data/                    ← Place SNAP Higgs files here (or synthetic data used)
│   ├── higgs-social_network.edgelist.gz
│   ├── higgs-retweet_network.edgelist.gz
│   └── higgs-activity_time.txt.gz
└── results/                 ← All outputs (plots + text summary)
```

---

## Model Architecture

### DBN Variables (per user, per time step t)

| Variable | Type     | Description |
|----------|----------|-------------|
| `E_t`    | Observed | Engagement count (retweets + replies + mentions) in 15-min bin |
| `Z_t`    | Latent   | User influence state — hidden, inferred via CAVI |
| `C_t`    | Target   | Binary cascade indicator (1 = viral event) |

### Generative Model

```
Z_t  |  Z_{t-1}  ~  N(A · Z_{t-1},  σ_z²)     [AR(1) transition]
E_t  |  Z_t      ~  Poisson(exp(Z_t))           [count observation]
C_t  |  Z_T      ~  Bernoulli(σ(w·Z_T + b))    [cascade prediction]
```

### Inference: Mean-Field CAVI

Approximate posterior `q(Z_t) = N(μ_t, v_t)` is fit by coordinate ascent:
1. Update each `q(Z_t)` holding others fixed.
2. Track ELBO convergence.
3. Final `μ_T` feeds the cascade logistic head.

---

## Running the Project

### Quick start (synthetic data — no download needed)
```bash
cd cascade_dbn
python main.py
```

### With real SNAP Higgs data
1. Download from: https://snap.stanford.edu/data/higgs-twitter.html
2. Place `.gz` files in `data/`
3. Run `python main.py`

---

## Outputs

After running, `results/` contains:

| File | Description |
|------|-------------|
| `roc_curves.png` | ROC curves for DBN, NetInf, Logistic |
| `elbo_convergence.png` | ELBO per CAVI iteration (sample users) |
| `engagement_series.png` | Observed E_t and inferred Z_t for a sample user |
| `proba_distribution.png` | Predicted probability histograms by true label |
| `summary_dashboard.png` | Bar chart comparing all metrics across models |
| `results_summary.txt` | Full numeric results |

---

## Baselines

| Model | Description |
|-------|-------------|
| **NetInf** | Deterministic edge-weight scoring from retweet graph (no uncertainty) |
| **Logistic** | Logistic regression on aggregate engagement features (no temporal structure) |

---

## References

1. Kempe, Kleinberg & Tardos (2003). *Maximizing the spread of influence through a social network.* KDD 2003.
2. Gomez-Rodriguez, Leskovec & Krause (2010). *Inferring networks of diffusion and influence.* KDD 2010. [NetInf]
3. Murphy (2002). *Dynamic Bayesian Networks.* PhD Dissertation, UC Berkeley.
4. Blei, Kucukelbir & McAuliffe (2017). *Variational inference: A review for statisticians.* JASA.
5. De Domenico et al. (2013). *The anatomy of a scientific rumor.* Scientific Reports. [Higgs dataset]
