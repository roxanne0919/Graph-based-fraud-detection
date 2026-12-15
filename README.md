# Graph Neural Network Based Fraud Detection

**Do connections help catch illicit transactions?**

A transaction risk-scoring system that takes in a transaction, returns a fraud probability, and explains which factors drove the score. The project compares a strong tabular baseline (XGBoost) against graph-based models (GNNs) that also read a transaction's neighbours, then serves the best system through a live dashboard that replays real transaction data as a stream.

> Fintech ML/AI Capstone, **Team 8**

---

## Table of Contents

- [Overview](#overview)
- [Research Question](#research-question)
- [Data](#data)
- [Approach](#approach)
- [Evaluation](#evaluation)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Troubleshooting](#troubleshooting)
- [Tech Stack](#tech-stack)
- [Limitations](#limitations)
- [Team](#team)
- [References](#references)

---

## Overview

Financial fraud and money laundering are rare events hidden inside enormous volumes of normal transactions. Banks, payment apps and crypto exchanges must screen every transaction in real time, and regulators increasingly expect each flag to come with a reason a human can check.

This project addresses three problems:

1. **Limited review capacity.** Analysts need a ranked list of what to look at first.
2. **Fraud works in networks.** Funds are split, chained through accounts, then merged. Models that score each transaction in isolation can miss this.
3. **Black-box scores are hard to act on.** Compliance teams need reasons, not just numbers.

## Research Question

Does knowing who a transaction is connected to improve detection over looking at the transaction alone?

To answer it, we benchmark:

| Model | Description |
| --- | --- |
| Rule-based filter | Hand-written rule set (baseline) |
| Logistic regression | Simple linear baseline |
| XGBoost | Tuned tabular model with class weighting and threshold tuning |
| GCN / GraphSAGE | Graph models that aggregate information from neighbouring transactions |
| Hybrid | Graph embeddings fed into XGBoost |

## Data

**Primary: [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)**

- Roughly 200k transactions as nodes and roughly 234k payment-flow edges
- 49 time steps and 166 anonymised features
- A small share labelled illicit, a larger share licit, the rest unlabelled
- Already structured as a graph

**Secondary (optional): IEEE-CIS Fraud Detection** from Kaggle, used only as a tabular generalisation check if time allows.

**Data handling**

- **Temporal split.** We train on earlier time steps and test on later ones, rather than splitting randomly. This mimics real deployment and avoids leakage.
- **Unlabelled nodes** are used for graph structure but not for supervised scoring.
- Both datasets are public and anonymised. No personal data is used. Please check and respect each dataset's licence terms.
- The datasets are static, so the live demo **replays held-out transactions in time order** as a simulated stream.

## Approach

1. Data ingestion and cleaning, temporal split
2. Baselines: rule-based filter, then logistic regression
3. Core model: XGBoost with class weighting and threshold tuning
4. Graph model: GCN or GraphSAGE, plus a hybrid where graph embeddings feed into XGBoost
5. Explainability: SHAP for the tabular model, GNNExplainer for graph flags
6. Serving: score, decision and top reasons
7. Monitoring: latency, error rate, score distribution and drift

## Evaluation

Accuracy is not used, because a model can score high accuracy while catching nothing. We report metrics suited to rare events:

- **PR-AUC**
- **Recall at a fixed false-positive rate**
- **Illicit-class F1**

Success means beating both the rule-based and logistic regression baselines, and reporting honestly whether the graph model adds value over XGBoost, and when.

## 

## Getting Started

These steps run the Streamlit dashboard locally.

### Prerequisites

- Python 3.10 or newer (recommended)
- `pip`
- The project data folder from Google Drive (see step 1)

### 1. Get the files

1. Download `app.py` from this repository.
2. Download the shared Drive folder, which contains three folders:
   - `models/`: trained model artifacts
   - `processed/`: processed dataset files
   - `reports/`: evaluation outputs
3. Put `app.py` in the **same folder** as those three folders, so it looks like this:

```
your-folder/
├── app.py
├── models/
├── processed/
└── reports/
```

> **Drive link:** *add the shared folder link here*

### 2. Create a virtual environment and install dependencies

From inside the parent folder (`your-folder/`), create and activate a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (Command Prompt)
venv\Scripts\activate.bat
```

Create a `requirements.txt` with the following contents (or use the one in this repo):

```
streamlit>=1.40
xgboost>=2.1
pandas>=2.2
numpy
pyarrow>=15
altair>=5
```

Then install:

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) and open it in your browser.

---

## Troubleshooting

| Problem | Likely cause and fix |
| --- | --- |
| `FileNotFoundError` for a model or data file | `models/`, `processed/` and `reports/` must sit in the same folder as `app.py`. Check the layout above and run the command from that folder. |
| `streamlit: command not found` | The virtual environment is not activated, or the install failed. Activate `venv` and re-run `pip install -r requirements.txt`. |
| `ModuleNotFoundError` (for example `xgboost`, `pyarrow`) | Dependencies are missing from the active environment. Re-run `pip install -r requirements.txt`. |
| Model fails to load or version warnings from XGBoost | Use the XGBoost version in `requirements.txt` (2.1 or newer). Models saved with a different major version may not load. |
| Port 8501 already in use | Run on another port: `streamlit run app.py --server.port 8502` |
| Blank page or stale content | Hard refresh the browser, or restart Streamlit. |

---

## Tech Stack

| Layer | Tools |
| --- | --- |
| Data and modelling | Python, pandas, scikit-learn, XGBoost |
| Graph ML | PyTorch, PyTorch Geometric |
| Explainability | SHAP, GNNExplainer |
| Experiment tracking | MLflow (or Weights & Biases) |
| API | FastAPI, Pydantic, Docker |
| Dashboard | Streamlit, Altair |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus and Grafana, or Evidently |

The dashboard in this repository needs only the packages listed in `requirements.txt`.

## Limitations

- The Elliptic dataset covers Bitcoin transactions with anonymised features, so results may not transfer directly to card or bank payment data.
- The live demo is a **replay** of historical data, not real-time production traffic.
- Labels are sparse: most nodes are unlabelled, which limits supervised evaluation.
- Findings on whether the graph model helps apply to this dataset and temporal split.

## Team

**Team 8**

| Name | Focus |
| --- | --- |
| William Edward Sugiharto | Data and evaluation |
| Roxanne Tan Li Thong | Model training and explainability |
| Prasanna Thiruvickram | Web app and deployment |

## References

- Weber et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*
- Chen and Guestrin (2016). *XGBoost: A Scalable Tree Boosting System.*
- Grinsztajn et al. (2022). *Why do tree-based models still outperform deep learning on tabular data?*
- Kipf and Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks.*
- Hamilton et al. (2017). *Inductive Representation Learning on Large Graphs* (GraphSAGE).
- Dal Pozzolo et al. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.*
- Lundberg and Lee (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP).
- Ying et al. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks.*
- Bellei et al. (2024). *The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset.*

> Please verify each citation and add links before submission.
