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

OUTPUT_DIR = BASE_DIR / "results" / "cost_sensitive"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

BATCH_SIZE = 8192
EPOCHS = 40
LEARNING_RATE = 0.001

# C_FP = 1, C_FN = 2, 5, 10
COST_CONFIGS = [
    {"name": "CS_FN_2", "C_FP": 1.0, "C_FN": 2.0},
    {"name": "CS_FN_5", "C_FP": 1.0, "C_FN": 5.0},
    {"name": "CS_FN_10", "C_FP": 1.0, "C_FN": 10.0}
]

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
    raise FileNotFoundError(
        f"Khong tim thay dataset: {DATA_PATH}"
    )

if not SPLIT_PATH.exists():
    raise FileNotFoundError(
        f"Khong tim thay split file: {SPLIT_PATH}"
    )

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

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
    raise ValueError(
        "Split indices khong khop voi dataset hien tai."
    )

if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
    raise ValueError("Train/Validation/Test co tap rong.")

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

print("\nDataset split:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", len(test_idx))

# Kiem tra nhan nhi phan
if not np.isin(y_train, [0, 1]).all():
    raise ValueError("Label phai chi gom 0 va 1.")


# ==================================================
# 5. STANDARDIZATION
# ==================================================

print("\nFitting StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

X_train_scaled = X_train_scaled.astype(np.float32)
X_val_scaled = X_val_scaled.astype(np.float32)

joblib.dump(
    scaler,
    OUTPUT_DIR / "scaler.joblib"
)

with open(
    OUTPUT_DIR / "feature_names.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        feature_names,
        f,
        ensure_ascii=False,
        indent=4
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


# ==================================================
# 7. LOGISTIC REGRESSION MODEL
# ==================================================

class LogisticRegressionModel(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        # Chi mot lop tuyen tinh
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):

        return self.linear(x).squeeze(1)


# ==================================================
# 8. COST-SENSITIVE LOSS
# ==================================================

def cost_sensitive_loss(
    logits,
    targets,
    c_fp,
    c_fn,
    normalization
):

    # BCE cho tung sample
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none"
    )

    # Trong so cho tung lop
    sample_cost = (
        c_fn * targets
        + c_fp * (1 - targets)
    )

    # Chuan hoa bang ty le lop cua tap Train
    sample_cost = sample_cost / normalization

    # Weighted BCE
    loss = sample_cost * bce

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

    # Threshold mac dinh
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

def train_model(
    model_name,
    loss_type,
    c_fp=1.0,
    c_fn=1.0,
    normalization=1.0
):

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    # Reproducibility
    set_seed(RANDOM_STATE)

    model = LogisticRegressionModel(
        input_dim=X_train_scaled.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_ap = -1.0
    best_state = None
    best_epoch = 0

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

            elif loss_type == "COST":

                loss = cost_sensitive_loss(
                    logits,
                    batch_y,
                    c_fp=c_fp,
                    c_fn=c_fn,
                    normalization=normalization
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

        # Chon checkpoint theo Validation AP
        if val_ap > best_ap:

            best_ap = val_ap
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

    training_time = time.time() - start_time

    if best_state is None:
        raise RuntimeError("Khong tao duoc checkpoint.")

    # Khoi phuc checkpoint tot nhat
    model.load_state_dict(best_state)

    y_pred, y_score, ap, roc = evaluate(model)

    # Classification report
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

    # Confusion Matrix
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

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print(f"\nAverage Precision: {ap:.6f}")
    print(f"ROC-AUC: {roc:.6f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Training time: {training_time:.2f}s")

    # ==================================================
    # SAVE RESULTS
    # ==================================================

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
        "C_FP": float(c_fp),
        "C_FN": float(c_fn),
        "normalization": float(normalization),
        "evaluation_set": "Validation",
        "best_epoch": int(best_epoch),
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

        f.write(f"MODEL: {model_name}\n\n")
        f.write(report_text)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
        f.write(f"\n\nAverage Precision: {ap:.6f}")
        f.write(f"\nROC-AUC: {roc:.6f}")
        f.write(f"\nBest epoch: {best_epoch}")

    return results


# ==================================================
# 11. CALCULATE TRAIN CLASS PROPORTION
# ==================================================

n_positive = np.sum(y_train == 1)
n_negative = np.sum(y_train == 0)

positive_rate = n_positive / len(y_train)
negative_rate = n_negative / len(y_train)

print("\nTrain class proportions:")
print(f"Benign: {negative_rate:.6f}")
print(f"Attack: {positive_rate:.6f}")


# ==================================================
# 12. RUN EXPERIMENTS
# ==================================================

all_results = []

# BCE baseline
bce_result = train_model(
    model_name="BCE",
    loss_type="BCE"
)

all_results.append(bce_result)

# Cost-sensitive experiments
for config in COST_CONFIGS:

    c_fp = config["C_FP"]
    c_fn = config["C_FN"]

    # Expected average class cost in Train
    normalization = (
        c_fp * negative_rate
        + c_fn * positive_rate
    )

    result = train_model(
        model_name=config["name"],
        loss_type="COST",
        c_fp=c_fp,
        c_fn=c_fn,
        normalization=normalization
    )

    all_results.append(result)


# ==================================================
# 13. COMPARISON
# ==================================================

comparison = []

for result in all_results:

    report = result["classification_report"]
    cm = result["confusion_matrix"]

    comparison.append({
        "Model": result["model"],
        "C_FP": result["C_FP"],
        "C_FN": result["C_FN"],
        "Best Epoch": result["best_epoch"],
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
    OUTPUT_DIR / "cost_sensitive_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 80)
print("COST-SENSITIVE COMPARISON")
print("=" * 80)

print(comparison_df.to_string(index=False))

print("\nCompleted.")
print("Output:", OUTPUT_DIR.resolve())
