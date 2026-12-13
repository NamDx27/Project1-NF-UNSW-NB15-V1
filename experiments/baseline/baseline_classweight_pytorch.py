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
import joblib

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

OUTPUT_DIR = BASE_DIR / "results" / "baseline_classweight"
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
    raise FileNotFoundError(
        f"Không tìm thấy dataset: {DATA_PATH}\n"
        "Hãy đặt file CSV cùng thư mục với script."
    )

if not SPLIT_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy split file: {SPLIT_PATH}\n"
        "Hãy đặt split_indices.npz cùng thư mục với script."
    )

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

if "Label" not in df.columns:
    raise ValueError("Dataset không có cột Label.")

y_all = df["Label"].to_numpy(dtype=np.float32)

# Giữ đúng 10 đặc trưng đã sử dụng trong các thí nghiệm trước.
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
        f"Đang có {len(feature_names)} đặc trưng, kỳ vọng 10.\n"
        f"Các cột hiện tại: {feature_names}"
    )

X_all = X_df.to_numpy(dtype=np.float32)

print("Dataset shape:", X_all.shape)
print("Features:", feature_names)
print("\nLabel distribution:")
print(pd.Series(y_all).value_counts().sort_index())


# ----------------------------
# 4. LOAD FIXED TRAIN/VAL/TEST SPLIT
# ----------------------------

split_data = np.load(SPLIT_PATH)

train_idx = split_data["train_idx"]
val_idx = split_data["val_idx"]
test_idx = split_data["test_idx"]

# Kiểm tra ba tập không trùng lặp và phủ toàn bộ dữ liệu.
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
y_val = y_all[val_idx]

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", len(test_idx), "(không sử dụng trong script này)")

print("\nTrain label counts:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nValidation label counts:")
print(pd.Series(y_val).value_counts().sort_index())


# ----------------------------
# 5. STANDARDIZATION
# ----------------------------

print("\nFitting StandardScaler on Train only...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_val_scaled = scaler.transform(X_val).astype(np.float32)

joblib.dump(scaler, OUTPUT_DIR / "standard_scaler.joblib")

with open(OUTPUT_DIR / "feature_names.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(feature_names))


# ----------------------------
# 6. CONVERT TO PYTORCH TENSORS
# ----------------------------

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(
    y_train.reshape(-1, 1), dtype=torch.float32
)

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)
y_val_np = y_val.astype(np.int64)


# ----------------------------
# 7. COMPUTE BALANCED CLASS WEIGHTS
# ----------------------------

n_negative = int(np.sum(y_train == 0))
n_positive = int(np.sum(y_train == 1))
n_train = len(y_train)

# Equivalent to sklearn's "balanced" class weights:
# weight_c = N / (number_of_classes * count_c)
weight_0 = n_train / (2.0 * n_negative)
weight_1 = n_train / (2.0 * n_positive)

print("\nBalanced class weights:")
print(f"Class 0 (Benign): {weight_0:.6f}")
print(f"Class 1 (Attack): {weight_1:.6f}")
print(f"Positive/negative weight ratio: {weight_1 / weight_0:.4f}")


# ----------------------------
# 8. MODEL
# ----------------------------

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


# ----------------------------
# 9. VALIDATION
# ----------------------------

def evaluate_model(model):
    model.eval()

    with torch.no_grad():
        logits = model(X_val_tensor).squeeze(1).cpu().numpy()
        probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(logits, -80, 80))
        )

    # Keep threshold = 0.5 for consistency with the previous experiments.
    predictions = (probabilities >= 0.5).astype(np.int64)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_val_np,
        predictions,
        average="binary",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_val_np,
        predictions,
        labels=[0, 1],
    )

    metrics = {
        "precision_attack": float(precision),
        "recall_attack": float(recall),
        "f1_attack": float(f1),
        "average_precision": float(
            average_precision_score(y_val_np, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_val_np, probabilities)),
        "accuracy": float(accuracy_score(y_val_np, predictions)),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_val_np,
            predictions,
            target_names=["Benign", "Attack"],
            digits=6,
            zero_division=0,
        ),
    }

    return metrics, probabilities


# ----------------------------
# 10. TRAINING FUNCTION
# ----------------------------

def train_model(model_name, use_class_weight=False):
    print("\n" + "=" * 65)
    print("Training:", model_name)
    print("=" * 65)

    set_seed(RANDOM_STATE)

    model = LogisticRegressionModel(
        input_dim=len(feature_names)
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    n_samples = len(X_train_tensor)

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        # Shuffle training examples every epoch.
        permutation = torch.randperm(n_samples)

        total_loss = 0.0
        total_seen = 0

        for start in range(0, n_samples, BATCH_SIZE):
            batch_indices = permutation[start:start + BATCH_SIZE]

            batch_x = X_train_tensor[batch_indices].to(DEVICE)
            batch_y = y_train_tensor[batch_indices].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_x)

            # Per-sample Binary Cross Entropy.
            bce = F.binary_cross_entropy_with_logits(
                logits,
                batch_y,
                reduction="none",
            )

            if use_class_weight:
                # Apply balanced class weight to each sample according to
                # its true class. This is weighted BCE.
                sample_weights = torch.where(
                    batch_y >= 0.5,
                    torch.full_like(batch_y, weight_1),
                    torch.full_like(batch_y, weight_0),
                )
                loss = (bce * sample_weights).mean()
            else:
                # Baseline: ordinary BCE, no class weighting.
                loss = bce.mean()

            loss.backward()
            optimizer.step()

            batch_size = len(batch_indices)
            total_loss += loss.item() * batch_size
            total_seen += batch_size

        train_loss = total_loss / total_seen

        # Evaluate on Validation only.
        val_metrics, _ = evaluate_model(model)

        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_ap": val_metrics["average_precision"],
            "val_precision": val_metrics["precision_attack"],
            "val_recall": val_metrics["recall_attack"],
            "val_f1": val_metrics["f1_attack"],
        }
        history.append(history_row)

        # Select best checkpoint using Validation Average Precision.
        if val_metrics["average_precision"] > best_ap:
            best_ap = val_metrics["average_precision"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Loss: {train_loss:.6f} | "
                f"Val AP: {val_metrics['average_precision']:.6f} | "
                f"Best AP: {best_ap:.6f} (epoch {best_epoch})"
            )

    # Restore best checkpoint.
    model.load_state_dict(best_state)

    final_metrics, val_probabilities = evaluate_model(model)

    final_metrics["model"] = model_name
    final_metrics["best_epoch"] = best_epoch
    final_metrics["class_weighting"] = (
        "balanced" if use_class_weight else "none"
    )
    final_metrics["class_weight_0"] = (
        float(weight_0) if use_class_weight else 1.0
    )
    final_metrics["class_weight_1"] = (
        float(weight_1) if use_class_weight else 1.0
    )
    final_metrics["threshold"] = 0.5

    # Save model checkpoint.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": len(feature_names),
            "feature_names": feature_names,
            "best_epoch": best_epoch,
            "random_state": RANDOM_STATE,
            "use_class_weight": use_class_weight,
            "class_weight_0": final_metrics["class_weight_0"],
            "class_weight_1": final_metrics["class_weight_1"],
        },
        OUTPUT_DIR / f"{model_name.lower()}_model.pth",
    )

    # Save metrics, report, history and validation probabilities.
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
        y_true=y_val_np,
        y_probability=val_probabilities,
        threshold=np.array([0.5]),
    )

    print("\nFinal Validation results:")
    print(final_metrics["classification_report"])
    print("Confusion Matrix:")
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
# 11. RUN BOTH EXPERIMENTS
# ----------------------------

baseline_metrics = train_model(
    model_name="Baseline_PyTorch",
    use_class_weight=False,
)

class_weight_metrics = train_model(
    model_name="ClassWeight_PyTorch",
    use_class_weight=True,
)


# ----------------------------
# 12. SAVE COMPARISON CSV
# ----------------------------

comparison_rows = []

for metrics in [baseline_metrics, class_weight_metrics]:
    comparison_rows.append({
        "Model": metrics["model"],
        "Best Epoch": metrics["best_epoch"],
        "Attack Precision": metrics["precision_attack"],
        "Attack Recall": metrics["recall_attack"],
        "Attack F1": metrics["f1_attack"],
        "Average Precision": metrics["average_precision"],
        "ROC-AUC": metrics["roc_auc"],
        "Accuracy": metrics["accuracy"],
        "TN": metrics["TN"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "TP": metrics["TP"],
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_path = OUTPUT_DIR / "baseline_classweight_pytorch_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 65)
print("FINAL COMPARISON — VALIDATION")
print("=" * 65)
print(comparison_df.to_string(index=False))

print("\nSaved results to:", OUTPUT_DIR)
print("Comparison file:", comparison_path)
print("\nReminder: Test was not loaded or evaluated.")
