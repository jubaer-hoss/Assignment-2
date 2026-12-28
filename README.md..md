# Federated ECG Arrhythmia Classification (FedAvg vs. FedProx)

This repository implements a 5-class 1D Convolutional Neural Network (`ECG1DCNN`) for ECG heartbeat classification across simulated hospital/clinic clients in a Federated Learning (FL) setup, comparing **FedAvg** (IID and Non-IID) and **FedProx** (Non-IID) against a **Centralized Upper-Bound** baseline.

## Overview

- **Data Pipeline:** Loads MIT-BIH arrhythmia CSV files (`./data/mitbih_train.csv` and `./data/mitbih_test.csv`) if present, or falls back to a synthetic 5-class ECG beat generator (`n_samples = 5000`, `seq_len = 187`, `num_classes = 5`). Preprocessing handles non-finite values, pads/truncates sequences to length `187`, and applies `StandardScaler` fit strictly on training data.
- **Client Partitioning:** Supports uniform **IID** splitting and label-skewed **Non-IID** splitting via a Dirichlet distribution (`dirichlet_alpha = 0.3`) across `5` clients (`N`, `S`, `V`, `F`, `Q` classes).
- **Models & Baselines:** Trains a 3-block 1D CNN (`Conv1d` + `BatchNorm1d` + `ReLU` + pooling + `Linear` classifier) over `15` communication rounds (`2` local epochs per round, `batch_size = 64`, `lr = 1e-3`, `fedprox_mu = 0.01`) across four baselines:
  1. `FedAvg (IID)`
  2. `FedAvg (Non-IID)`
  3. `FedProx (Non-IID)`
  4. `Centralized Upper-Bound`
- **Evaluation & Artifacts:** Computes accuracy, macro and weighted precision/recall/F1, macro ROC-AUC and PR-AUC, per-class metrics, confusion matrices, convergence curves, and client class-distribution tables/charts.

## Repository Files & Artifacts

- `fl_ecg_federated.py` (your training script) — Data loading/preprocessing, IID & Dirichlet Non-IID partitioning, `ECG1DCNN` architecture, FedAvg/FedProx/Centralized training loops, evaluation metrics, and plot generation.
- `client_distribution_iid.csv` — Per-client sample counts across classes `N`, `S`, `V`, `F`, and `Q` under the IID partition (~17,509–17,514 beats per client; 87,554 total).
- `client_distribution_noniid.csv` — Per-client sample counts under Dirichlet Non-IID (`alpha = 0.3`), ranging from `1,797` beats (Client 1) to `31,564` beats (Client 4) across `5` clients (87,554 total).
- `client_distributions.png` — Side-by-side stacked bar charts comparing client class distributions for IID vs. Non-IID (`alpha = 0.3`).
- `fl_ecg_curves.png` — Test accuracy and Macro-F1 progression across rounds/epochs for Centralized, FedAvg (IID), FedAvg (Non-IID), and FedProx (Non-IID).
- `cm_fedavg_non_iid.png` — Confusion matrix for `FedAvg (Non-IID)` across the five arrhythmia classes.

## Requirements

- Python 3.x
- `torch`
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install torch numpy pandas matplotlib seaborn scikit-learn