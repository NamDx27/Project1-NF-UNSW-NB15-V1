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
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from project_config import ROOT_DIR, PROCESSED_DATA_PATH, SPLIT_PATH
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
    confusion_matrix, classification_report
)

BASE = ROOT_DIR
DATA_PATH = PROCESSED_DATA_PATH

OUTPUT_DIR = BASE / "results" / "test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32768
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURES = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
    "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
    "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS"
]

# Thresholds previously selected using Validation only.
# Do not change these after looking at Test results.
THRESHOLDS = {
    "Baseline BCE": 0.102537,
    "Class Weight": 0.650487,
    "Under-sampling": 0.542211,
    "Over-sampling": 0.706434,
    "Focal Loss": 0.493586,
    "Cost-Sensitive FN=10": 0.493404,
}

# Checkpoint/scaler paths follow the OUTPUT_DIR and naming conventions
# in the four supplied training scripts.
MODEL_CONFIGS = [
    {
        "name": "Baseline BCE",
        "checkpoint": BASE / "results" / "baseline_classweight" / "baseline_pytorch_model.pth",
        "scaler_type": "joblib",
        "scaler": BASE / "results" / "baseline_classweight" / "standard_scaler.joblib",
        "checkpoint_type": "dict",
    },
    {
        "name": "Class Weight",
        "checkpoint": BASE / "results" / "baseline_classweight" / "classweight_pytorch_model.pth",
        "scaler_type": "joblib",
        "scaler": BASE / "results" / "baseline_classweight" / "standard_scaler.joblib",
        "checkpoint_type": "dict",
    },
    {
        "name": "Under-sampling",
        "checkpoint": BASE / "results" / "resampling" / "undersampling_pytorch_model.pth",
        "scaler_type": "torch_info",
        "scaler": BASE / "results" / "resampling" / "scaler_info.pth",
        "checkpoint_type": "dict",
    },
    {
        "name": "Over-sampling",
        "checkpoint": BASE / "results" / "resampling" / "oversampling_pytorch_model.pth",
        "scaler_type": "torch_info",
        "scaler": BASE / "results" / "resampling" / "scaler_info.pth",
        "checkpoint_type": "dict",
    },
    {
        "name": "Focal Loss",
        "checkpoint": BASE / "results" / "focal_alpha_090" / "focal_loss" / "model.pth",
        "scaler_type": "joblib",
        "scaler": BASE / "results" / "focal_alpha_090" / "scaler.joblib",
        "checkpoint_type": "state_dict",
    },
    {
        "name": "Cost-Sensitive FN=10",
        "checkpoint": BASE / "results" / "cost_sensitive" / "cs_fn_10" / "model.pth",
        "scaler_type": "joblib",
        "scaler": BASE / "results" / "cost_sensitive" / "scaler.joblib",
        "checkpoint_type": "state_dict",
    },
]


class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(1)


def load_scaler(config):
    scaler_path = config["scaler"]
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy scaler cho {config['name']}: {scaler_path}"
        )

    if config["scaler_type"] == "joblib":
        scaler = joblib.load(scaler_path)
        if hasattr(scaler, "feature_names_in_"):
            if list(scaler.feature_names_in_) != FEATURES:
                raise ValueError(f"Thứ tự feature của scaler không khớp: {config['name']}")
        return scaler

    info = torch.load(scaler_path, map_location="cpu", weights_only=False)
    mean = info["mean"].cpu().numpy()
    scale = info["scale"].cpu().numpy()
    names = info.get("feature_names")
    if names is not None and list(names) != FEATURES:
        raise ValueError(f"Thứ tự feature của scaler không khớp: {config['name']}")
    return mean, scale


def transform_with_scaler(x, scaler, scaler_type):
    if scaler_type == "joblib":
        return scaler.transform(x).astype(np.float32)
    mean, scale = scaler
    return ((x - mean) / scale).astype(np.float32)


def load_model(config):
    checkpoint_path = config["checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint cho {config['name']}: {checkpoint_path}"
        )

    model = LogisticRegressionModel(input_dim=len(FEATURES)).to(DEVICE)
    saved = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    if config["checkpoint_type"] == "dict":
        state = saved["model_state_dict"]
        saved_features = saved.get("feature_names")
        if saved_features is not None and list(saved_features) != FEATURES:
            raise ValueError(f"Thứ tự feature trong checkpoint không khớp: {config['name']}")
    else:
        state = saved

    model.load_state_dict(state)
    model.eval()
    return model


def predict_in_batches(model, x):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), BATCH_SIZE):
            batch = torch.from_numpy(x[start:start + BATCH_SIZE]).to(DEVICE)
            logits = model(batch)
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs)


def evaluate_one(config, x_test, y_test, attack_names):
    scaler = load_scaler(config)
    x_scaled = transform_with_scaler(x_test, scaler, config["scaler_type"])
    model = load_model(config)
    probabilities = predict_in_batches(model, x_scaled)

    threshold = THRESHOLDS[config["name"]]
    predictions = (probabilities >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    result = {
        "Method": config["name"],
        "Threshold_from_Validation": threshold,
        "Precision_Attack": precision_score(y_test, predictions, zero_division=0),
        "Recall_Attack": recall_score(y_test, predictions, zero_division=0),
        "F1_Attack": f1_score(y_test, predictions, zero_division=0),
        "Average_Precision": average_precision_score(y_test, probabilities),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }

    report = classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Benign", "Attack"], zero_division=0
    )
    (OUTPUT_DIR / f"{safe_name(config['name'])}_classification_report.txt").write_text(
        report, encoding="utf-8"
    )

    pred_df = pd.DataFrame({
        "y_true": y_test,
        "y_probability": probabilities,
        "y_pred": predictions,
        "threshold": threshold,
        "Attack": attack_names,
    })
    pred_df.to_csv(
        OUTPUT_DIR / f"{safe_name(config['name'])}_test_predictions.csv",
        index=False, encoding="utf-8-sig"
    )

    # Subgroup recall uses Attack category only for analysis; training remains binary.
    subgroup_rows = []
    for attack in sorted(pd.Series(attack_names[y_test == 1]).dropna().unique()):
        mask = (y_test == 1) & (attack_names == attack)
        n = int(mask.sum())
        detected = int((predictions[mask] == 1).sum())
        subgroup_rows.append({
            "Method": config["name"],
            "Attack": attack,
            "Support": n,
            "Detected": detected,
            "Recall": detected / n if n else 0.0,
        })
    return result, subgroup_rows


def safe_name(name):
    return (
        name.lower().replace(" ", "_").replace("-", "_")
        .replace("=", "").replace("/", "_")
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {DATA_PATH}")
    if SPLIT_PATH is None:
        raise FileNotFoundError(
            "Không tìm thấy split_indices.npz ở thư mục gốc hoặc class_weight_results."
        )

    print("Device:", DEVICE)
    print("Dataset:", DATA_PATH)
    print("Split:", SPLIT_PATH)

    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + ["Label", "Attack"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset thiếu cột: {missing}")

    split = np.load(SPLIT_PATH)
    train_idx, val_idx, test_idx = split["train_idx"], split["val_idx"], split["test_idx"]
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    if (
        len(all_idx) != len(df)
        or len(np.unique(all_idx)) != len(df)
        or all_idx.min() < 0
        or all_idx.max() >= len(df)
    ):
        raise ValueError("Split indices không hợp lệ hoặc không khớp dataset.")

    # Test is read only here. No fitting, resampling, threshold tuning, or training.
    x_test = df.iloc[test_idx][FEATURES].to_numpy(dtype=np.float32)
    y_test = df.iloc[test_idx]["Label"].to_numpy(dtype=np.int64)
    attack_names = df.iloc[test_idx]["Attack"].fillna("Unknown").astype(str).to_numpy()

    print(f"Test samples: {len(test_idx):,}")
    print("Test label counts:", pd.Series(y_test).value_counts().sort_index().to_dict())

    results, subgroup_results = [], []
    for config in MODEL_CONFIGS:
        print(f"\nEvaluating: {config['name']}")
        result, subgroup = evaluate_one(config, x_test, y_test, attack_names)
        results.append(result)
        subgroup_results.extend(subgroup)
        print(
            f"Precision={result['Precision_Attack']:.4f} | "
            f"Recall={result['Recall_Attack']:.4f} | "
            f"F1={result['F1_Attack']:.4f} | "
            f"AP={result['Average_Precision']:.4f} | "
            f"ROC-AUC={result['ROC_AUC']:.4f}"
        )

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "test_metrics_all_methods.csv",
        index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(subgroup_results).to_csv(
        OUTPUT_DIR / "test_recall_by_attack_type.csv",
        index=False, encoding="utf-8-sig"
    )

    metadata = {
        "evaluation_set": "Test",
        "test_samples": int(len(test_idx)),
        "thresholds_source": "Validation",
        "training_performed": False,
        "test_used_for_model_selection": False,
        "methods": [c["name"] for c in MODEL_CONFIGS],
    }
    (OUTPUT_DIR / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nHoàn tất. Kết quả lưu tại:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
