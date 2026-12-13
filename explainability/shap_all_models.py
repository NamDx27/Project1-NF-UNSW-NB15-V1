from pathlib import Path
import sys

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "project_config.py").is_file()),
    Path(__file__).resolve().parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from pathlib import Path
import numpy as np
import pandas as pd
import torch
import shap
import joblib
import matplotlib.pyplot as plt
from project_config import ROOT_DIR, PROCESSED_DATA_PATH, SPLIT_PATH
BASE = ROOT_DIR
DATA_PATH = PROCESSED_DATA_PATH

OUTPUT_DIR = BASE / "results" / "shap_all_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS"
]

MODELS = {
    "Baseline_BCE": {
        "model": "results/baseline_classweight/baseline_pytorch_model.pth",
        "scaler": "results/baseline_classweight/standard_scaler.joblib",
        "scaler_type": "joblib"
    },
    "Class_Weight": {
        "model": "results/baseline_classweight/classweight_pytorch_model.pth",
        "scaler": "results/baseline_classweight/standard_scaler.joblib",
        "scaler_type": "joblib"
    },
    "Undersampling": {
        "model": "results/resampling/undersampling_pytorch_model.pth",
        "scaler": "results/resampling/scaler_info.pth",
        "scaler_type": "torch"
    },
    "Oversampling": {
        "model": "results/resampling/oversampling_pytorch_model.pth",
        "scaler": "results/resampling/scaler_info.pth",
        "scaler_type": "torch"
    },
    "Focal_Loss": {
        "model": "results/focal_alpha_090/focal_loss/model.pth",
        "scaler": "results/focal_alpha_090/scaler.joblib",
        "scaler_type": "joblib"
    },
    "Cost_Sensitive": {
        "model": "results/cost_sensitive/cs_fn_10/model.pth",
        "scaler": "results/cost_sensitive/scaler.joblib",
        "scaler_type": "joblib"
    }
}


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_scaler(path, scaler_type):
    if scaler_type == "joblib":
        scaler = joblib.load(path)
        mean = scaler.mean_
        scale = scaler.scale_
    else:
        scaler = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )
        mean = scaler["mean"]
        scale = scaler["scale"]

    return (
        to_numpy(mean).reshape(-1),
        to_numpy(scale).reshape(-1)
    )


def load_model_parameters(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint

    if not isinstance(state, dict):
        raise ValueError("Checkpoint không chứa state_dict hợp lệ.")

    weight_keys = [
        key for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and value.ndim == 2
        and tuple(value.shape) == (1, len(FEATURES))
    ]

    if len(weight_keys) != 1:
        raise ValueError(
            f"Không xác định được weight trong {path}. "
            f"Các key: {list(state.keys())}"
        )

    weight_key = weight_keys[0]
    bias_key = weight_key.rsplit(".", 1)[0] + ".bias"

    if bias_key not in state:
        raise KeyError(f"Không tìm thấy bias: {bias_key}")

    weight = to_numpy(state[weight_key]).reshape(-1)
    bias = float(to_numpy(state[bias_key]).reshape(-1)[0])

    return weight, bias


def find_split_key(data, candidates):
    for key in candidates:
        if key in data.files:
            return data[key]

    raise KeyError(
        f"Không tìm thấy key. Các key hiện có: {data.files}"
    )


if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

split_path = SPLIT_PATH

if not split_path.exists():
    raise FileNotFoundError(f"Không tìm thấy split file: {split_path}")

print("Đang đọc dataset...")

df = pd.read_csv(DATA_PATH)

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Dataset thiếu các đặc trưng: {missing_features}"
    )

X = df[FEATURES].astype(np.float32).to_numpy()

with np.load(split_path) as split:
    train_idx = find_split_key(
        split,
        ["train_idx", "train_indices", "train"]
    )

    test_idx = find_split_key(
        split,
        ["test_idx", "test_indices", "test"]
    )

rng = np.random.default_rng(42)

if len(train_idx) < 1000 or len(test_idx) < 2000:
    raise ValueError("Train hoặc Test không đủ số mẫu.")

background_idx = rng.choice(
    train_idx,
    size=1000,
    replace=False
)

explain_idx = rng.choice(
    test_idx,
    size=2000,
    replace=False
)

results = []

for name, config in MODELS.items():

    print(f"\n{'=' * 55}")
    print(f"ĐANG CHẠY SHAP: {name}")
    print("=" * 55)

    model_path = BASE / config["model"]
    scaler_path = BASE / config["scaler"]

    if not model_path.exists():
        print(f"BỎ QUA: Không tìm thấy model: {model_path}")
        continue

    if not scaler_path.exists():
        print(f"BỎ QUA: Không tìm thấy scaler: {scaler_path}")
        continue

    try:
        weight, bias = load_model_parameters(model_path)

        mean, scale = load_scaler(
            scaler_path,
            config["scaler_type"]
        )

        if len(mean) != len(FEATURES):
            raise ValueError("Scaler không khớp số đặc trưng.")

        if len(scale) != len(FEATURES):
            raise ValueError("Scale không khớp số đặc trưng.")

        if np.any(scale == 0):
            raise ValueError("Scaler có scale bằng 0.")

        X_scaled = (X - mean) / scale

        X_background = X_scaled[background_idx]
        X_explain = X_scaled[explain_idx]

        explainer = shap.LinearExplainer(
            (weight, bias),
            X_background
        )

        raw_values = explainer(X_explain)

        shap_values = shap.Explanation(
            values=raw_values.values,
            base_values=raw_values.base_values,
            data=X_explain,
            feature_names=FEATURES
        )

        values = shap_values.values

        model_dir = OUTPUT_DIR / name
        model_dir.mkdir(parents=True, exist_ok=True)

        importance = pd.DataFrame({
            "Feature": FEATURES,
            "Mean_abs_SHAP": np.abs(values).mean(axis=0)
        }).sort_values(
            "Mean_abs_SHAP",
            ascending=False
        )

        importance.to_csv(
            model_dir / "feature_importance.csv",
            index=False
        )

        pd.DataFrame(
            values,
            columns=FEATURES
        ).to_csv(
            model_dir / "shap_values.csv",
            index=False
        )

        plt.figure()
        shap.plots.beeswarm(
            shap_values,
            max_display=10,
            show=False
        )
        plt.tight_layout()
        plt.savefig(
            model_dir / "shap_summary.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

        plt.figure()
        shap.plots.bar(
            shap_values,
            max_display=10,
            show=False
        )
        plt.tight_layout()
        plt.savefig(
            model_dir / "shap_bar.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

        importance["Model"] = name
        results.append(importance)

        print("HOÀN THÀNH:", name)
        print(importance.to_string(index=False))

    except Exception as error:
        print(f"LỖI Ở {name}: {error}")


if results:
    comparison = pd.concat(
        results,
        ignore_index=True
    )

    comparison.to_csv(
        OUTPUT_DIR / "shap_comparison_all_models.csv",
        index=False
    )

    ranking = comparison.pivot(
        index="Feature",
        columns="Model",
        values="Mean_abs_SHAP"
    )

    ranking.to_csv(
        OUTPUT_DIR / "shap_comparison_matrix.csv"
    )

    print("\n" + "=" * 55)
    print("ĐÃ HOÀN THÀNH SHAP!")
    print(f"Số mô hình thành công: {len(results)}/{len(MODELS)}")
    print(f"Kết quả lưu tại: {OUTPUT_DIR}")
    print("=" * 55)

else:
    print("\nKhông có mô hình nào chạy SHAP thành công.")
