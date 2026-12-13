from pathlib import Path
import sys

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "project_config.py").is_file()),
    Path(__file__).resolve().parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from pathlib import Path
import json
import copy
import time
import random
from project_config import ROOT_DIR, PROCESSED_DATA_PATH, SPLIT_PATH
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = ROOT_DIR
DATA_PATH = PROCESSED_DATA_PATH

OUTPUT_DIR = BASE_DIR / "results" / "focal_alpha_090"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

BATCH_SIZE = 8192
EPOCHS = 40
LEARNING_RATE = 0.001
ALPHA = 0.90            #Thay đổi trọng số alpha
GAMMA = 2.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 3. LOAD DATA
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

if not SPLIT_PATH.exists():
    raise FileNotFoundError(SPLIT_PATH)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

y = df["Label"].astype(np.float32)

X = df.drop(
    columns=[
        "Label",
        "Attack",
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR"
    ]
)

feature_names = X.columns.tolist()

X = X.to_numpy(dtype=np.float32)
y = y.to_numpy(dtype=np.float32)

print("Dataset shape:", X.shape)
print("Number of features:", len(feature_names))

print("\nLabel distribution:")
print(pd.Series(y).value_counts().sort_index())


# ==================================================
# 4. LOAD EXISTING SPLIT
# ==================================================

split_data = np.load(SPLIT_PATH)

train_idx = split_data["train_idx"]
val_idx = split_data["val_idx"]
test_idx = split_data["test_idx"]

all_indices = np.concatenate([
    train_idx,
    val_idx,
    test_idx
])

if (
    len(all_indices) != len(df)
    or len(np.unique(all_indices)) != len(df)
    or all_indices.min() < 0
    or all_indices.max() >= len(df)
):
    raise ValueError("Split indices không khớp dataset.")

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", len(test_idx))


# ==================================================
# 5. STANDARDIZATION
# ==================================================

print("\nFitting StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Convert to float32
X_train_scaled = X_train_scaled.astype(np.float32)
X_val_scaled = X_val_scaled.astype(np.float32)

joblib.dump(
    scaler,
    OUTPUT_DIR / "scaler.joblib"
)


# ==================================================
# 6. PYTORCH DATASET
# ==================================================

train_dataset = TensorDataset(
    torch.from_numpy(X_train_scaled),
    torch.from_numpy(y_train)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

X_val_tensor = torch.from_numpy(
    X_val_scaled
).to(DEVICE)

y_val_tensor = torch.from_numpy(
    y_val
).to(DEVICE)


# ==================================================
# 7. LOGISTIC REGRESSION MODEL
# ==================================================

class LogisticRegressionModel(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        # Chi mot lop tuyen tinh, khong co hidden layer
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):

        return self.linear(x).squeeze(1)


# ==================================================
# 8. FOCAL LOSS
# ==================================================

def focal_loss(logits, targets, gamma=2.0, alpha=None):

    # BCE cho tung sample
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none"
    )

    # Xac suat gan cho lop dung
    p_t = torch.exp(-bce)

    # Focal Loss, chua su dung Alpha
    loss = ((1 - p_t) ** gamma) * bce

    # Dieu chinh trong so neu co Alpha
    if alpha is not None:

        alpha_t = (
            alpha * targets
            + (1 - alpha) * (1 - targets)
        )

        loss = alpha_t * loss

    return loss.mean()


# ==================================================
# 9. EVALUATION FUNCTION
# ==================================================

def evaluate(model):

    model.eval()

    with torch.no_grad():

        logits = model(X_val_tensor)

        probabilities = torch.sigmoid(logits)

        y_score = probabilities.cpu().numpy()

    y_pred = (y_score >= 0.5).astype(int)

    ap = average_precision_score(
        y_val,
        y_score
    )

    roc = roc_auc_score(
        y_val,
        y_score
    )

    return y_pred, y_score, ap, roc


# ==================================================
# 10. TRAINING FUNCTION
# ==================================================

def train_model(model_name, loss_type):

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    # Reinitialize seed to keep initial conditions comparable
    set_seed(RANDOM_STATE)

    model = LogisticRegressionModel(
        input_dim=X_train_scaled.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_ap = -1
    best_state = None
    history = []

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)

            if loss_type == "BCE":

                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    batch_y
                )

            elif loss_type == "FOCAL":

                loss = focal_loss(
                    logits,
                    batch_y,
                    gamma=GAMMA,
                    alpha=ALPHA
                )

            else:
                raise ValueError("Unknown loss type.")

            loss.backward()

            optimizer.step()

            batch_size = len(batch_y)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples

        # Validation
        _, _, val_ap, val_roc = evaluate(model)

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_loss,
            "validation_AP": val_ap,
            "validation_ROC_AUC": val_roc
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f} "
            f"Val AP: {val_ap:.6f} "
            f"Val ROC-AUC: {val_roc:.6f}"
        )

        # Save best checkpoint based on validation AP
        if val_ap > best_ap:

            best_ap = val_ap

            best_state = copy.deepcopy(
                model.state_dict()
            )

    training_time = time.time() - start_time

    # Restore best checkpoint
    model.load_state_dict(best_state)

    y_pred, y_score, ap, roc = evaluate(model)

    # Metrics
    report_text = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Attack"],
        zero_division=0
    )

    report_dict = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Attack"],
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nCLASSIFICATION REPORT")
    print(report_text)

    print("CONFUSION MATRIX")
    print(cm)

    print(f"\nAverage Precision: {ap:.6f}")
    print(f"ROC-AUC: {roc:.6f}")
    print(f"Training time: {training_time:.2f}s")

    # Save results
    model_dir = OUTPUT_DIR / model_name.lower()
    model_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        model_dir / "model.pth"
    )

    pd.DataFrame(history).to_csv(
        model_dir / "training_history.csv",
        index=False
    )

    np.savez_compressed(
        model_dir / "validation_predictions.npz",
        y_true=y_val,
        y_pred=y_pred,
        y_score=y_score
    )

    results = {
        "model": model_name,
        "loss": loss_type,
        "gamma": GAMMA if loss_type == "FOCAL" else None,
        "alpha": ALPHA if loss_type == "FOCAL" else None,
        "evaluation_set": "Validation",
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "training_time_seconds": float(training_time),
        "average_precision": float(ap),
        "roc_auc": float(roc),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        },
        "classification_report": report_dict
    }

    with open(
        model_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=4
        )

    with open(
        model_dir / "report.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report_text)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
        f.write(f"\n\nAverage Precision: {ap:.6f}")
        f.write(f"\nROC-AUC: {roc:.6f}")

    return results


# ==================================================
# 11. RUN EXPERIMENTS
# ==================================================

bce_results = train_model(
    model_name="BCE",
    loss_type="BCE"
)

focal_results = train_model(
    model_name="Focal_Loss",
    loss_type="FOCAL"
)


# ==================================================
# 12. COMPARISON
# ==================================================

comparison = []

for result in [bce_results, focal_results]:

    report = result["classification_report"]

    cm = result["confusion_matrix"]

    comparison.append({
        "Model": result["model"],
        "Attack Precision": report["Attack"]["precision"],
        "Attack Recall": report["Attack"]["recall"],
        "Attack F1": report["Attack"]["f1-score"],
        "Average Precision": result["average_precision"],
        "ROC-AUC": result["roc_auc"],
        "FP": cm["FP"],
        "FN": cm["FN"]
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUTPUT_DIR / "focal_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("FOCAL LOSS EXPERIMENT COMPARISON")
print("=" * 70)

print(comparison_df.to_string(index=False))

print("\nCompleted.")
print("Output:", OUTPUT_DIR.resolve())
