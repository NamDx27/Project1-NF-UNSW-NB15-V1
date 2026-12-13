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
import random
import copy
from project_config import ROOT_DIR, PROCESSED_DATA_PATH, SPLIT_PATH
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
    accuracy_score,
)


# ----------------------------
# 1. CONFIGURATION
# ----------------------------

BASE_DIR = ROOT_DIR
DATA_PATH = PROCESSED_DATA_PATH

OUTPUT_DIR = BASE_DIR / "results" / "resampling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BATCH_SIZE = 8192
EPOCHS = 40
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


# ----------------------------
# 2. REPRODUCIBILITY
# ----------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------
# 3. LOAD DATASET
# ----------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Không tìm thấy dataset: {DATA_PATH}")

if not SPLIT_PATH.exists():
    raise FileNotFoundError(f"Không tìm thấy split file: {SPLIT_PATH}")

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

if "Label" not in df.columns:
    raise ValueError("Dataset không có cột Label.")

y_all = df["Label"].to_numpy(dtype=np.int64)

DROP_COLUMNS = [
    "Label",
    "Attack",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
]

X_df = df.drop(columns=DROP_COLUMNS, errors="raise")
feature_names = X_df.columns.tolist()

if len(feature_names) != 10:
    raise ValueError(
        f"Kỳ vọng 10 đặc trưng, hiện có {len(feature_names)}: {feature_names}"
    )

X_all = X_df.to_numpy(dtype=np.float32)

print("Dataset shape:", X_all.shape)
print("Features:", feature_names)


# ----------------------------
# 4. LOAD FIXED SPLIT
# ----------------------------

split_data = np.load(SPLIT_PATH)

train_idx = split_data["train_idx"]
val_idx = split_data["val_idx"]
test_idx = split_data["test_idx"]

all_indices = np.concatenate([train_idx, val_idx, test_idx])

if (
    len(all_indices) != len(df)
    or len(np.unique(all_indices)) != len(df)
    or all_indices.min() < 0
    or all_indices.max() >= len(df)
):
    raise ValueError("Split indices không hợp lệ hoặc không khớp dataset.")

X_train = X_all[train_idx]
y_train = y_all[train_idx]

X_val = X_all[val_idx]
y_val = y_all[val_idx].astype(np.int64)

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", len(test_idx), "(không sử dụng)")

print("\nOriginal Train distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nValidation distribution (natural):")
print(pd.Series(y_val).value_counts().sort_index())


# ----------------------------
# 5. STANDARDIZATION
# ----------------------------

# Fit scaler on the ORIGINAL training set before resampling.
# This keeps feature scaling consistent across all three experiments.
print("\nFitting StandardScaler on original Train only...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_val_scaled = scaler.transform(X_val).astype(np.float32)

torch.save(
    {
        "mean": torch.tensor(scaler.mean_, dtype=torch.float64),
        "scale": torch.tensor(scaler.scale_, dtype=torch.float64),
        "feature_names": feature_names,
    },
    OUTPUT_DIR / "scaler_info.pth",
)

with open(OUTPUT_DIR / "feature_names.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(feature_names))

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)


# ----------------------------
# 6. RESAMPLING FUNCTIONS
# ----------------------------

def random_undersample(X, y, seed=42):
    """Keep all minority samples; randomly downsample majority class."""
    rng = np.random.default_rng(seed)

    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    if len(idx_0) < len(idx_1):
        raise ValueError("Class 0 is not the majority class as expected.")

    selected_0 = rng.choice(idx_0, size=len(idx_1), replace=False)
    selected = np.concatenate([selected_0, idx_1])
    rng.shuffle(selected)

    return X[selected], y[selected]


def random_oversample(X, y, seed=42):
    """Keep all majority samples; randomly oversample minority with replacement."""
    rng = np.random.default_rng(seed)

    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    if len(idx_1) < len(idx_0):
        extra_1 = rng.choice(
            idx_1,
            size=len(idx_0) - len(idx_1),
            replace=True,
        )
        selected = np.concatenate([idx_0, idx_1, extra_1])
    else:
        extra_0 = rng.choice(
            idx_0,
            size=len(idx_1) - len(idx_0),
            replace=True,
        )
        selected = np.concatenate([idx_0, idx_1, extra_0])

    rng.shuffle(selected)
    return X[selected], y[selected]


# Construct the three training datasets.
X_train_original = X_train_scaled
y_train_original = y_train

X_train_under, y_train_under = random_undersample(
    X_train_scaled, y_train, seed=RANDOM_STATE
)

X_train_over, y_train_over = random_oversample(
    X_train_scaled, y_train, seed=RANDOM_STATE
)

train_sets = {
    "Original_PyTorch": (X_train_original, y_train_original),
    "Undersampling_PyTorch": (X_train_under, y_train_under),
    "Oversampling_PyTorch": (X_train_over, y_train_over),
}

print("\nTraining distributions after resampling:")
for name, (_, labels) in train_sets.items():
    counts = pd.Series(labels).value_counts().sort_index().to_dict()
    print(f"{name}: {counts}, total={len(labels)}")


# ----------------------------
# 7. MODEL
# ----------------------------

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


# ----------------------------
# 8. VALIDATION
# ----------------------------

def evaluate_model(model):
    model.eval()

    with torch.no_grad():
        logits = model(X_val_tensor).squeeze(1).cpu().numpy()
        probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(logits, -80, 80))
        )

    predictions = (probabilities >= 0.5).astype(np.int64)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_val,
        predictions,
        average="binary",
        zero_division=0,
    )

    cm = confusion_matrix(y_val, predictions, labels=[0, 1])

    metrics = {
        "precision_attack": float(precision),
        "recall_attack": float(recall),
        "f1_attack": float(f1),
        "average_precision": float(
            average_precision_score(y_val, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "accuracy": float(accuracy_score(y_val, predictions)),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_val,
            predictions,
            target_names=["Benign", "Attack"],
            digits=6,
            zero_division=0,
        ),
    }

    return metrics, probabilities


# ----------------------------
# 9. TRAINING FUNCTION
# ----------------------------

def train_one_experiment(model_name, X_train_exp, y_train_exp):
    print("\n" + "=" * 70)
    print("Training:", model_name)
    print("=" * 70)

    # Reset initialization and shuffling seed for reproducibility.
    set_seed(RANDOM_STATE)

    model = LogisticRegressionModel(
        input_dim=len(feature_names)
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    X_exp_tensor = torch.tensor(X_train_exp, dtype=torch.float32)
    y_exp_tensor = torch.tensor(
        y_train_exp.reshape(-1, 1),
        dtype=torch.float32,
    )

    n_samples = len(X_exp_tensor)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        permutation = torch.randperm(n_samples)
        total_loss = 0.0
        total_seen = 0

        for start in range(0, n_samples, BATCH_SIZE):
            batch_indices = permutation[start:start + BATCH_SIZE]

            batch_x = X_exp_tensor[batch_indices].to(DEVICE)
            batch_y = y_exp_tensor[batch_indices].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_x)

            # Ordinary BCE for all resampling experiments.
            loss = F.binary_cross_entropy_with_logits(
                logits,
                batch_y,
            )

            loss.backward()
            optimizer.step()

            batch_size = len(batch_indices)
            total_loss += loss.item() * batch_size
            total_seen += batch_size

        train_loss = total_loss / total_seen

        val_metrics, _ = evaluate_model(model)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_ap": val_metrics["average_precision"],
            "val_precision": val_metrics["precision_attack"],
            "val_recall": val_metrics["recall_attack"],
            "val_f1": val_metrics["f1_attack"],
        })

        # Use the same checkpoint selection rule as the other PyTorch methods.
        if val_metrics["average_precision"] > best_ap:
            best_ap = val_metrics["average_precision"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Loss={train_loss:.6f} | "
                f"Val AP={val_metrics['average_precision']:.6f} | "
                f"Best AP={best_ap:.6f} (epoch {best_epoch})"
            )

    model.load_state_dict(best_state)
    final_metrics, val_probabilities = evaluate_model(model)

    final_metrics["model"] = model_name
    final_metrics["best_epoch"] = best_epoch
    final_metrics["threshold"] = 0.5
    final_metrics["train_samples"] = int(n_samples)
    final_metrics["train_benign"] = int(np.sum(y_train_exp == 0))
    final_metrics["train_attack"] = int(np.sum(y_train_exp == 1))

    # Save checkpoint and artifacts.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": len(feature_names),
            "feature_names": feature_names,
            "best_epoch": best_epoch,
            "random_state": RANDOM_STATE,
            "method": model_name,
        },
        OUTPUT_DIR / f"{model_name.lower()}_model.pth",
    )

    with open(
        OUTPUT_DIR / f"{model_name.lower()}_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(final_metrics, f, indent=4, ensure_ascii=False)

    with open(
        OUTPUT_DIR / f"{model_name.lower()}_report.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(final_metrics["classification_report"])

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_history.csv",
        index=False,
    )

    np.savez_compressed(
        OUTPUT_DIR / f"{model_name.lower()}_validation_predictions.npz",
        y_true=y_val,
        y_probability=val_probabilities,
        threshold=np.array([0.5]),
    )

    print("\nValidation report:")
    print(final_metrics["classification_report"])
    print("Confusion matrix:")
    print(np.array(final_metrics["confusion_matrix"]))
    print(
        f"Precision={final_metrics['precision_attack']:.4f} | "
        f"Recall={final_metrics['recall_attack']:.4f} | "
        f"F1={final_metrics['f1_attack']:.4f} | "
        f"AP={final_metrics['average_precision']:.4f} | "
        f"ROC-AUC={final_metrics['roc_auc']:.4f}"
    )
    print(
        f"FP={final_metrics['FP']} | FN={final_metrics['FN']} | "
        f"Best epoch={best_epoch}"
    )

    return final_metrics


# ----------------------------
# 10. RUN EXPERIMENTS
# ----------------------------

results = []

for name, (X_exp, y_exp) in train_sets.items():
    metrics = train_one_experiment(name, X_exp, y_exp)
    results.append(metrics)


# ----------------------------
# 11. SAVE COMPARISON TABLE
# ----------------------------

comparison_rows = []

for m in results:
    comparison_rows.append({
        "Model": m["model"],
        "Best Epoch": m["best_epoch"],
        "Train Samples": m["train_samples"],
        "Train Benign": m["train_benign"],
        "Train Attack": m["train_attack"],
        "Attack Precision": m["precision_attack"],
        "Attack Recall": m["recall_attack"],
        "Attack F1": m["f1_attack"],
        "Average Precision": m["average_precision"],
        "ROC-AUC": m["roc_auc"],
        "Accuracy": m["accuracy"],
        "TN": m["TN"],
        "FP": m["FP"],
        "FN": m["FN"],
        "TP": m["TP"],
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_path = OUTPUT_DIR / "resampling_pytorch_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 80)
print("RESAMPLING COMPARISON — VALIDATION")
print("=" * 80)
print(comparison_df.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("Comparison file:", comparison_path)
print("\nReminder: Validation keeps natural distribution; Test was not evaluated.")
