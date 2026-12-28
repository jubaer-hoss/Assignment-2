import os

import random

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns



import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader



from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler, label_binarize

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    average_precision_score,

    confusion_matrix,

)





# PART 1: Imports, Configuration & Data Preprocessing (Phase A)

SEED = 42

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}", flush=True)



CONFIG = {

    "num_clients": 5,              # K = 5 simulated hospital/clinic clients

    "comm_rounds": 15,             # R = 15 communication rounds

    "local_epochs": 2,             # E = 2 local epochs per round

    "client_fraction": 1.0,        # C = 1.0 (fraction of clients per round)

    "batch_size": 64,

    "lr": 1e-3,

    "dirichlet_alpha": 0.3,        # Lower alpha => stronger Non-IID skew

    "fedprox_mu": 0.01,            # Proximal term weight for FedProx baseline

    "seq_len": 187,                # Standard MIT-BIH beat length (187 samples)

    "num_classes": 5,              # N (0), S (1), V (2), F (3), Q (4)

}



CLASS_NAMES = ["N (Normal)", "S (SVEB)", "V (VEB)", "F (Fusion)", "Q (Unknown)"]





def generate_synthetic_ecg_dataset(n_samples=5000, seq_len=187, num_classes=5):

    """Generates realistic 1D ECG heartbeat windows across 5 arrhythmia classes."""

    class_priors = np.array([0.45, 0.15, 0.18, 0.10, 0.12])

    class_priors /= class_priors.sum()

    y = np.random.choice(num_classes, size=n_samples, p=class_priors)



    t = np.linspace(0, 1, seq_len)

    X = np.zeros((n_samples, seq_len), dtype=np.float32)



    for i in range(n_samples):

        c = y[i]

        wander = 0.08 * np.sin(2 * np.pi * np.random.uniform(0.5, 1.5) * t + np.random.uniform(0, 2 * np.pi))

        noise = np.random.normal(0, 0.04, size=seq_len)



        p_center = np.random.uniform(0.18, 0.24)

        qrs_center = np.random.uniform(0.42, 0.48)

        t_center = np.random.uniform(0.68, 0.76)



        p_amp = 0.18 if c != 1 else 0.08

        qrs_amp = 1.0 if c in [0, 1] else (1.35 if c == 2 else 0.85)

        qrs_width = 0.025 if c in [0, 4] else (0.045 if c == 2 else 0.035)

        t_amp = 0.30 if c != 2 else -0.25



        beat = (

            p_amp * np.exp(-0.5 * ((t - p_center) / 0.035) ** 2)

- 0.20 * np.exp(-0.5 * ((t - (qrs_center - 0.025)) / 0.015) ** 2)

            + qrs_amp * np.exp(-0.5 * ((t - qrs_center) / qrs_width) ** 2)

- 0.28 * np.exp(-0.5 * ((t - (qrs_center + 0.025)) / 0.018) ** 2)

            + t_amp * np.exp(-0.5 * ((t - t_center) / 0.06) ** 2)

            + wander

            + noise

        )



        if c == 1:

            beat += 0.15 * np.sin(2 * np.pi * 6 * t)

        elif c == 2:

            beat += 0.22 * np.cos(2 * np.pi * 3 * t)

        elif c == 3:

            beat += 0.14 * np.sin(2 * np.pi * 4.5 * t) * np.cos(np.pi * t)

        elif c == 4:

            beat[int(0.35 * seq_len)] += 0.75



        X[i] = beat.astype(np.float32)



    return X, y.astype(np.int64)





def load_and_preprocess_data(seq_len=187, num_classes=5):

    """Load MIT-BIH CSV files from common project locations.

    Put both files in a folder named 'data' beside this Python script,
    or set the ECG_DATA_DIR environment variable to their folder.
    """
    from pathlib import Path

    script_dir = Path(__file__).resolve().parent
    current_dir = Path.cwd()
    env_data_dir = os.environ.get("ECG_DATA_DIR")

    candidate_dirs = []
    if env_data_dir:
        candidate_dirs.append(Path(env_data_dir).expanduser())
    candidate_dirs.extend([
        script_dir / "data",
        script_dir,
        current_dir / "data",
        current_dir,
    ])

    data_dir = None
    for folder in candidate_dirs:
        train_candidate = folder / "mitbih_train.csv"
        test_candidate = folder / "mitbih_test.csv"
        if train_candidate.is_file() and test_candidate.is_file():
            data_dir = folder
            break

    if data_dir is None:
        searched = "\n".join(f"  - {folder}" for folder in candidate_dirs)
        raise FileNotFoundError(
            "MIT-BIH CSV files were not found. The code checked these folders:\n"
            f"{searched}\n\n"
            "Put mitbih_train.csv and mitbih_test.csv together in a 'data' "
            "folder beside this .py file, or set ECG_DATA_DIR to their folder. "
            "The program stops instead of silently using synthetic data."
        )

    train_path = data_dir / "mitbih_train.csv"
    test_path = data_dir / "mitbih_test.csv"
    print(f"Loaded MIT-BIH training data: {train_path}", flush=True)
    print(f"Loaded MIT-BIH testing data:  {test_path}", flush=True)

    df_train = pd.read_csv(train_path, header=None)
    df_test = pd.read_csv(test_path, header=None)

    X_train_raw = df_train.iloc[:, :-1].values.astype(np.float32)
    y_train = df_train.iloc[:, -1].values.astype(np.int64)
    X_test_raw = df_test.iloc[:, :-1].values.astype(np.float32)
    y_test = df_test.iloc[:, -1].values.astype(np.int64)

    expected_labels = set(range(num_classes))
    actual_labels = set(np.unique(np.concatenate([y_train, y_test])).tolist())
    if not actual_labels.issubset(expected_labels):
        raise ValueError(
            f"Unexpected label values {sorted(actual_labels)}. "
            f"Expected class labels 0 to {num_classes - 1}."
        )



    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)

    X_test_raw = np.nan_to_num(X_test_raw, nan=0.0, posinf=0.0, neginf=0.0)



    def adjust_length(arr, target_len):

        cur_len = arr.shape[1]

        if cur_len == target_len:

            return arr

        elif cur_len > target_len:

            return arr[:, :target_len]

        else:

            return np.pad(arr, ((0, 0), (0, target_len - cur_len)), mode="constant")



    X_train_raw = adjust_length(X_train_raw, seq_len)

    X_test_raw = adjust_length(X_test_raw, seq_len)



    # Fit scaler only on training data to avoid test leakage

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)

    X_test = scaler.transform(X_test_raw).astype(np.float32)

    return X_train, y_train, X_test, y_test





def partition_iid(X, y, num_clients=5):

    indices = np.arange(len(y))

    np.random.shuffle(indices)

    splits = np.array_split(indices, num_clients)

    return {cid: (X[idx], y[idx]) for cid, idx in enumerate(splits)}





def partition_non_iid_dirichlet(X, y, num_clients=5, alpha=0.3, num_classes=5):

    N = len(y)

    client_indices = [[] for _ in range(num_clients)]



    for c in range(num_classes):

        idx_c = np.where(y == c)[0]

        np.random.shuffle(idx_c)

        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))

        proportions = np.array([

            p * (len(client_indices[j]) < (N / num_clients) * 1.5)

            for j, p in enumerate(proportions)

        ])

        proportions = proportions / (proportions.sum() + 1e-12)

        split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]

        splits = np.split(idx_c, split_points)

        for j in range(num_clients):

            client_indices[j].extend(splits[j].tolist())



    for j in range(num_clients):

        if len(client_indices[j]) < 20:

            extra = np.random.choice(N, size=(20 - len(client_indices[j])), replace=False)

            client_indices[j].extend(extra.tolist())

        np.random.shuffle(client_indices[j])



    return {cid: (X[np.array(idxs)], y[np.array(idxs)]) for cid, idxs in enumerate(client_indices)}






def save_client_distribution_graph(iid_clients, non_iid_clients, class_names):
    """Plot class counts assigned to each client for IID and Non-IID partitions."""
    num_classes = len(class_names)
    client_ids = sorted(iid_clients.keys())
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for clients, title, ax, distribution_name in [
        (iid_clients, "IID client distribution", axes[0], "IID"),
        (non_iid_clients, "Non-IID client distribution", axes[1], "Non-IID"),
    ]:
        counts = np.zeros((len(client_ids), num_classes), dtype=int)
        for pos, cid in enumerate(client_ids):
            _, labels = clients[cid]
            class_counts = np.bincount(labels.astype(int), minlength=num_classes)[:num_classes]
            counts[pos] = class_counts
            row = {"Distribution": distribution_name, "Client": f"Client {cid + 1}"}
            row.update({class_names[k]: int(class_counts[k]) for k in range(num_classes)})
            row["Total"] = int(class_counts.sum())
            rows.append(row)

        bottom = np.zeros(len(client_ids), dtype=int)
        x_labels = [f"Client {cid + 1}" for cid in client_ids]
        for class_idx, class_name in enumerate(class_names):
            ax.bar(x_labels, counts[:, class_idx], bottom=bottom, label=class_name)
            bottom += counts[:, class_idx]
        ax.set_title(title)
        ax.set_xlabel("Federated clients")
        ax.set_ylabel("Number of training samples")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("ECG Class Distribution Across Federated Clients")
    fig.tight_layout()
    fig.savefig("client_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv("client_distributions.csv", index=False)
    print("Saved client_distributions.png and client_distributions.csv", flush=True)

def make_client_loaders(client_dict, batch_size=64, val_ratio=0.2):

    loaders = {}

    for cid, (Xc, yc) in client_dict.items():

        if len(yc) >= 10 and len(np.unique(yc)) > 1:

            try:

                X_tr, X_va, y_tr, y_va = train_test_split(

                    Xc, yc, test_size=val_ratio, stratify=yc, random_state=SEED + cid

                )

            except ValueError:

                X_tr, X_va, y_tr, y_va = train_test_split(

                    Xc, yc, test_size=val_ratio, random_state=SEED + cid

                )

        else:

            split_idx = max(1, int(len(yc) * (1 - val_ratio)))

            X_tr, y_tr = Xc[:split_idx], yc[:split_idx]

            X_va, y_va = Xc[split_idx:], yc[split_idx:]

            if len(y_va) == 0:

                X_va, y_va = X_tr, y_tr



        train_ds = TensorDataset(torch.tensor(X_tr).unsqueeze(1), torch.tensor(y_tr, dtype=torch.long))

        val_ds = TensorDataset(torch.tensor(X_va).unsqueeze(1), torch.tensor(y_va, dtype=torch.long))

        loaders[cid] = {

            "train": DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True),

            "val": DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False),

            "n_train": len(train_ds),

        }

    return loaders





# ==============================================================================

# PART 2: Model Architecture, Aggregation & Evaluation Functions (Phase B & C)

# ==============================================================================

class ECG1DCNN(nn.Module):

    def __init__(self, seq_len=187, num_classes=5):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(1, 32, kernel_size=7, padding=3),

            nn.BatchNorm1d(32),

            nn.ReLU(),

            nn.MaxPool1d(2),



            nn.Conv1d(32, 64, kernel_size=5, padding=2),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.MaxPool1d(2),



            nn.Conv1d(64, 128, kernel_size=3, padding=1),

            nn.BatchNorm1d(128),

            nn.ReLU(),

            nn.AdaptiveAvgPool1d(8),

        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 8, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, num_classes),

        )



    def forward(self, x):

        return self.classifier(self.features(x))





def evaluate_model(model, data_loader, num_classes=5, detailed=False):

    model.eval()

    all_probs, all_preds, all_targets = [], [], []



    with torch.no_grad():

        for bx, by in data_loader:

            bx = bx.to(DEVICE)

            probs = F.softmax(model(bx), dim=1).cpu().numpy()

            preds = np.argmax(probs, axis=1)

            all_probs.append(probs)

            all_preds.append(preds)

            all_targets.append(by.numpy())



    y_prob = np.vstack(all_probs)

    y_pred = np.concatenate(all_preds)

    y_true = np.concatenate(all_targets)



    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    roc_list, pr_list = [], []

    for c in range(num_classes):

        try:

            roc_list.append(roc_auc_score(y_true_bin[:, c], y_prob[:, c]))

        except ValueError:

            roc_list.append(np.nan)

        try:

            pr_list.append(average_precision_score(y_true_bin[:, c], y_prob[:, c]))

        except ValueError:

            pr_list.append(np.nan)



    res = {

        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),

        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),

        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),

        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),

        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),

        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),

        "macro_roc_auc": float(np.nanmean(roc_list)),

        "macro_pr_auc": float(np.nanmean(pr_list)),

    }



    if detailed:

        res["per_class_recall"] = recall_score(

            y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0

        )

        res["per_class_f1"] = f1_score(

            y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0

        )

        res["per_class_roc_auc"] = roc_list

        res["per_class_pr_auc"] = pr_list

        res["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))



    return res





def fedavg_aggregate(updates):

    total_samples = sum(n for _, n in updates)

    avg_state = {}

    first_state = updates[0][0]

    for key in first_state.keys():

        avg_tensor = torch.zeros_like(first_state[key], dtype=torch.float32)

        for state_d, n_samples in updates:

            avg_tensor += (float(n_samples) / float(total_samples)) * state_d[key].to(torch.float32)

        avg_state[key] = avg_tensor.to(first_state[key].dtype)

    return avg_state





def local_train_client(global_model, train_loader, epochs=2, lr=1e-3, algo="fedavg", mu=0.01):

    model = ECG1DCNN(CONFIG["seq_len"], CONFIG["num_classes"]).to(DEVICE)

    model.load_state_dict(global_model.state_dict())

    global_params = [p.detach().clone() for p in model.parameters()]



    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    criterion = nn.CrossEntropyLoss()



    model.train()

    for _ in range(epochs):

        for bx, by in train_loader:

            bx, by = bx.to(DEVICE), by.to(DEVICE)

            optimizer.zero_grad()

            loss = criterion(model(bx), by)

            if algo == "fedprox":

                prox_term = torch.tensor(0.0, device=DEVICE)

                for p_loc, p_glob in zip(model.parameters(), global_params):

                    prox_term = prox_term + ((p_loc - p_glob) ** 2).sum()

                loss = loss + (mu / 2.0) * prox_term

            loss.backward()

            optimizer.step()



    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}





def run_federated_experiment(client_loaders, test_loader, algo="fedavg", label="FL"):

    global_model = ECG1DCNN(CONFIG["seq_len"], CONFIG["num_classes"]).to(DEVICE)

    client_ids = list(client_loaders.keys())

    num_selected = max(1, int(round(len(client_ids) * CONFIG["client_fraction"])))

    history = {"round": [], "accuracy": [], "macro_f1": []}



    print(f"\n>>> Starting {label}...", flush=True)

    for r in range(1, CONFIG["comm_rounds"] + 1):

        selected_ids = np.random.choice(client_ids, size=num_selected, replace=False)

        updates = [

            (

                local_train_client(

                    global_model,

                    client_loaders[cid]["train"],

                    epochs=CONFIG["local_epochs"],

                    lr=CONFIG["lr"],

                    algo=algo,

                    mu=CONFIG["fedprox_mu"],

                ),

                client_loaders[cid]["n_train"],

            )

            for cid in selected_ids

        ]

        agg_state = fedavg_aggregate(updates)

        global_model.load_state_dict({k: v.to(DEVICE) for k, v in agg_state.items()})



        # Evaluate the current global model on the same held-out test set after each round.
        m = evaluate_model(global_model, test_loader, CONFIG["num_classes"])

        history["round"].append(r)

        history["accuracy"].append(m["accuracy"])

        history["macro_f1"].append(m["macro_f1"])



        if r in [1, 5, 10, CONFIG["comm_rounds"]]:

            print(f"  Round {r:02d} | Acc: {m['accuracy']:.4f} | Macro-F1: {m['macro_f1']:.4f}", flush=True)



    final_res = evaluate_model(global_model, test_loader, CONFIG["num_classes"], detailed=True)

    return global_model, history, final_res





def run_centralized_baseline(X_train, y_train, test_loader):

    model = ECG1DCNN(CONFIG["seq_len"], CONFIG["num_classes"]).to(DEVICE)

    train_ds = TensorDataset(torch.tensor(X_train).unsqueeze(1), torch.tensor(y_train, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])

    criterion = nn.CrossEntropyLoss()

    history = {"round": [], "accuracy": [], "macro_f1": []}



    print("\n>>> Starting Centralized Upper-Bound...", flush=True)

    for ep in range(1, CONFIG["comm_rounds"] + 1):

        model.train()

        for bx, by in train_loader:

            bx, by = bx.to(DEVICE), by.to(DEVICE)

            optimizer.zero_grad()

            loss = criterion(model(bx), by)

            loss.backward()

            optimizer.step()



        m = evaluate_model(model, test_loader, CONFIG["num_classes"])

        history["round"].append(ep)

        history["accuracy"].append(m["accuracy"])

        history["macro_f1"].append(m["macro_f1"])



        if ep in [1, 5, 10, CONFIG["comm_rounds"]]:

            print(f"  Epoch {ep:02d} | Acc: {m['accuracy']:.4f} | Macro-F1: {m['macro_f1']:.4f}", flush=True)



    final_res = evaluate_model(model, test_loader, CONFIG["num_classes"], detailed=True)

    return model, history, final_res





# ==============================================================================

# PART 3 & PART 4: Run All Baselines, Print Comparison Table & Save Plots

# ==============================================================================

def main():

    X_train, y_train, X_test, y_test = load_and_preprocess_data(CONFIG["seq_len"], CONFIG["num_classes"])

    test_ds = TensorDataset(torch.tensor(X_test).unsqueeze(1), torch.tensor(y_test, dtype=torch.long))

    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False)



    iid_clients = partition_iid(X_train, y_train, CONFIG["num_clients"])

    non_iid_clients = partition_non_iid_dirichlet(

        X_train, y_train, CONFIG["num_clients"], CONFIG["dirichlet_alpha"], CONFIG["num_classes"]

    )



    save_client_distribution_graph(iid_clients, non_iid_clients, CLASS_NAMES)

    iid_loaders = make_client_loaders(iid_clients, CONFIG["batch_size"])

    non_iid_loaders = make_client_loaders(non_iid_clients, CONFIG["batch_size"])



    print("\nClient Sample Counts (Non-IID):", flush=True)

    for cid, (_, yc) in non_iid_clients.items():

        print(f"  Client {cid}: total={len(yc)}, class_counts={np.bincount(yc, minlength=5).tolist()}", flush=True)



    # Run all 4 baselines

    _, hist_iid, res_iid = run_federated_experiment(

        iid_loaders, test_loader, algo="fedavg", label="1. FedAvg (IID)"

    )

    _, hist_non_iid, res_non_iid = run_federated_experiment(

        non_iid_loaders, test_loader, algo="fedavg", label="2. FedAvg (Non-IID)"

    )

    _, hist_fedprox, res_fedprox = run_federated_experiment(

        non_iid_loaders, test_loader, algo="fedprox", label="3. FedProx (Non-IID)"

    )

    _, hist_cent, res_cent = run_centralized_baseline(X_train, y_train, test_loader)



    # Final Comparison Table

    all_results = {

        "FedAvg (IID)": res_iid,

        "FedAvg (Non-IID)": res_non_iid,

        "FedProx (Non-IID)": res_fedprox,

        "Centralized Upper-Bound": res_cent,

    }



    summary_rows = []

    for name, m in all_results.items():

        summary_rows.append({

            "Model / Baseline": name,

            "Accuracy": round(m["accuracy"], 4),

            "Macro Prec": round(m["precision_macro"], 4),

            "Weighted Prec": round(m["precision_weighted"], 4),

            "Macro Rec": round(m["recall_macro"], 4),

            "Weighted Rec": round(m["recall_weighted"], 4),

            "Macro-F1": round(m["macro_f1"], 4),

            "Weighted-F1": round(m["weighted_f1"], 4),

            "Macro ROC-AUC": round(m["macro_roc_auc"], 4),

            "Macro PR-AUC": round(m["macro_pr_auc"], 4),

        })



    df_summary = pd.DataFrame(summary_rows)

    print("\n==================== FINAL COMPARISON TABLE ====================", flush=True)

    print(df_summary.to_string(index=False), flush=True)



    # IID vs. Non-IID Performance Gap

    acc_gap = res_iid["accuracy"] - res_non_iid["accuracy"]

    f1_gap = res_iid["macro_f1"] - res_non_iid["macro_f1"]

    print(f"\nIID vs. Non-IID (FedAvg) Gap -> Accuracy Gap: {acc_gap:+.4f} | Macro-F1 Gap: {f1_gap:+.4f}", flush=True)



    # Per-class Recall/F1 for every final global model
    per_class_rows = []
    for model_name, metrics in all_results.items():
        print(f"\nPer-Class Recall and F1 - {model_name}:", flush=True)
        for idx, cname in enumerate(CLASS_NAMES):
            rec = float(metrics["per_class_recall"][idx])
            f1v = float(metrics["per_class_f1"][idx])
            roc = float(metrics["per_class_roc_auc"][idx])
            pr = float(metrics["per_class_pr_auc"][idx])
            print(f"  {cname:14s} | Recall: {rec:.4f} | F1: {f1v:.4f} | ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}", flush=True)
            per_class_rows.append({"Model / Baseline": model_name, "Class": cname,
                                   "Recall": rec, "F1": f1v, "ROC-AUC": roc, "PR-AUC": pr})

    pd.DataFrame(per_class_rows).to_csv("per_class_metrics.csv", index=False)
    df_summary.to_csv("final_metrics.csv", index=False)

    # Save Convergence Curves

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rounds = hist_iid["round"]



    axes[0].plot(rounds, hist_cent["accuracy"], "k--", label="Centralized")

    axes[0].plot(rounds, hist_iid["accuracy"], "g-o", markersize=4, label="FedAvg (IID)")

    axes[0].plot(rounds, hist_non_iid["accuracy"], "r-s", markersize=4, label="FedAvg (Non-IID)")

    axes[0].plot(rounds, hist_fedprox["accuracy"], "b-^", markersize=4, label="FedProx (Non-IID)")

    axes[0].set_title("Test Accuracy vs. Communication Rounds")

    axes[0].set_xlabel("Round / Epoch")

    axes[0].set_ylabel("Accuracy")

    axes[0].legend()

    axes[0].grid(True, alpha=0.3)



    axes[1].plot(rounds, hist_cent["macro_f1"], "k--", label="Centralized")

    axes[1].plot(rounds, hist_iid["macro_f1"], "g-o", markersize=4, label="FedAvg (IID)")

    axes[1].plot(rounds, hist_non_iid["macro_f1"], "r-s", markersize=4, label="FedAvg (Non-IID)")

    axes[1].plot(rounds, hist_fedprox["macro_f1"], "b-^", markersize=4, label="FedProx (Non-IID)")

    axes[1].set_title("Macro-F1 vs. Communication Rounds")

    axes[1].set_xlabel("Round / Epoch")

    axes[1].set_ylabel("Macro F1-Score")

    axes[1].legend()

    axes[1].grid(True, alpha=0.3)



    plt.tight_layout()

    plt.savefig("fl_ecg_curves.png", dpi=150)

    plt.close()



    # Save final confusion matrix for every evaluated model
    for model_name, metrics in all_results.items():
        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        plt.figure(figsize=(7, 6))
        sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f"Final Confusion Matrix - {model_name}")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        plt.tight_layout()
        plt.savefig(f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    print("\nSaved client distribution graph, convergence curves, final/per-class metrics, and confusion matrices.", flush=True)

    print("SUCCESFULLY DONE !")





if __name__ == "__main__":

    main()