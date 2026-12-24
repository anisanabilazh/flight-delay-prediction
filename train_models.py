import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = "data_processed"
MODEL_DIR = "models"
RESULT_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

CAT_COLS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
NUM_COLS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "FLIGHT_NUMBER",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "SCHEDULED_ARRIVAL",
    "DISTANCE",
    "DEP_HOUR",
    "ARR_HOUR",
    "IS_WEEKEND",
]
TARGET_COL = "TARGET_DELAYED"


class FNNClassifier(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
    }


def best_threshold_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.7, 51):
        score = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, t
    return float(best_t)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_flights.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val_flights.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_flights.csv"))

    # Opsional: batasi sampel train jika CPU terasa berat saat eksperimen awal
    max_train_rows = int(os.environ.get("MAX_TRAIN_ROWS", "0"))
    if max_train_rows > 0 and len(train_df) > max_train_rows:
        train_df = train_df.sample(n=max_train_rows, random_state=42)
        print(f"Memakai subset train: {len(train_df):,} baris")

    for df in (train_df, val_df, test_df):
        for col in CAT_COLS:
            df[col] = df[col].astype(str).str.strip()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_COLS,
            ),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )

    X_train = preprocessor.fit_transform(train_df[CAT_COLS + NUM_COLS]).astype(np.float32)
    X_val = preprocessor.transform(val_df[CAT_COLS + NUM_COLS]).astype(np.float32)
    X_test = preprocessor.transform(test_df[CAT_COLS + NUM_COLS]).astype(np.float32)

    y_train = train_df[TARGET_COL].to_numpy(dtype=np.float32)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))

    # --- 1. Feedforward Neural Network (FNN) ---
    pos_count = max(float(y_train.sum()), 1.0)
    neg_count = max(float(len(y_train) - y_train.sum()), 1.0)
    pos_weight = torch.tensor([neg_count / pos_count], device=device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=4096,
        shuffle=True,
    )
    val_tensor = torch.from_numpy(X_val).to(device)
    test_tensor = torch.from_numpy(X_test).to(device)

    fnn = FNNClassifier(X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(fnn.parameters(), lr=1e-3, weight_decay=1e-4)

    t0 = time.time()
    best_val_pr, best_state = -1.0, None
    for epoch in range(1, 6):
        fnn.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(fnn(xb), yb)
            loss.backward()
            optimizer.step()

        fnn.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(fnn(val_tensor)).cpu().numpy()
        val_pr = average_precision_score(y_val, val_probs)
        print(f"[FNN] Epoch {epoch} | Val PR-AUC: {val_pr:.4f}")
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.cpu() for k, v in fnn.state_dict().items()}

    fnn.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    fnn.eval()
    with torch.no_grad():
        fnn_val_probs = torch.sigmoid(fnn(val_tensor)).cpu().numpy()
        fnn_test_probs = torch.sigmoid(fnn(test_tensor)).cpu().numpy()

    fnn_thr = best_threshold_f1(y_val.astype(int), fnn_val_probs)
    fnn_metrics = compute_metrics(y_test, fnn_test_probs, fnn_thr)
    fnn_metrics["train_seconds"] = round(time.time() - t0, 2)
    torch.save(best_state, os.path.join(MODEL_DIR, "fnn_model.pt"))

    # --- 2. TabNet ---
    t0 = time.time()
    tabnet = TabNetClassifier(
        n_d=32,
        n_a=32,
        n_steps=4,
        gamma=1.3,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 2e-2},
        scheduler_params={"step_size": 3, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type="entmax",
        verbose=1,
    )
    tabnet.fit(
        X_train=X_train,
        y_train=y_train.astype(int),
        eval_set=[(X_val, y_val.astype(int))],
        eval_name=["val"],
        eval_metric=["auc"],
        max_epochs=8,
        patience=3,
        batch_size=8192,
        virtual_batch_size=512,
    )
    tab_val_probs = tabnet.predict_proba(X_val)[:, 1]
    tab_test_probs = tabnet.predict_proba(X_test)[:, 1]
    tab_thr = best_threshold_f1(y_val.astype(int), tab_val_probs)
    tab_metrics = compute_metrics(y_test, tab_test_probs, tab_thr)
    tab_metrics["train_seconds"] = round(time.time() - t0, 2)
    tabnet.save_model(os.path.join(MODEL_DIR, "tabnet_model"))

    summary = {"fnn": fnn_metrics, "tabnet": tab_metrics}
    with open(os.path.join(RESULT_DIR, "model_comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PERBANDINGAN TEST SET ===")
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
