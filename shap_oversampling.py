
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "NF-UNSW-NB15_deduplicated.csv"
MODEL_PATH = BASE / "resampling_pytorch_results" / "oversampling_pytorch_model.pth"
SCALER_PATH = BASE / "resampling_pytorch_results" / "scaler_info.pth"

SPLIT_CANDIDATES = [
    BASE / "split_indices.npz",
    BASE / "class_weight_results" / "split_indices.npz"
]

OUTPUT_DIR = BASE / "shap_oversampling_results"
OUTPUT_DIR.mkdir(exist_ok=True)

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

def find_split_key(data, candidates):
    for key in candidates:
        if key in data.files:
            return data[key]
    raise KeyError(f"Không tìm thấy key. Các key hiện có: {data.files}")

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

for path in [DATA_PATH, MODEL_PATH, SCALER_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

split_path = next(
    (p for p in SPLIT_CANDIDATES if p.exists()),
    None
)

if split_path is None:
    raise FileNotFoundError("Không tìm thấy split_indices.npz")

df = pd.read_csv(DATA_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

scaler = torch.load(
    SCALER_PATH,
    map_location="cpu",
    weights_only=False
)

state = checkpoint.get("model_state_dict", checkpoint)

weight_key = next(
    k for k, v in state.items()
    if isinstance(v, torch.Tensor)
    and v.ndim == 2
    and v.shape[0] == 1
)

weight = to_numpy(state[weight_key]).reshape(-1)

bias_key = weight_key.replace("weight", "bias")
intercept = to_numpy(state[bias_key]).reshape(-1)[0]

if len(weight) != len(FEATURES):
    raise ValueError("Số trọng số không khớp 10 đặc trưng.")

mean = to_numpy(scaler["mean"]).reshape(-1)
scale = to_numpy(scaler["scale"]).reshape(-1)

X = df[FEATURES].astype(np.float32).to_numpy()
X_scaled = (X - mean) / scale

with np.load(split_path) as split:
    train_idx = find_split_key(
        split, ["train_idx", "train_indices", "train"]
    )
    test_idx = find_split_key(
        split, ["test_idx", "test_indices", "test"]
    )

rng = np.random.default_rng(42)

background_idx = rng.choice(
    train_idx, size=1000, replace=False
)

explain_idx = rng.choice(
    test_idx, size=2000, replace=False
)

X_background = X_scaled[background_idx]
X_explain = X_scaled[explain_idx]

explainer = shap.LinearExplainer(
    (weight, intercept),
    X_background
)

shap_values = explainer(X_explain)

values = shap_values.values

mean_abs = np.abs(values).mean(axis=0)

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Mean_abs_SHAP": mean_abs
}).sort_values(
    "Mean_abs_SHAP",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

pd.DataFrame(
    values,
    columns=FEATURES
).to_csv(
    OUTPUT_DIR / "shap_values_test.csv",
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
    OUTPUT_DIR / "shap_summary.png",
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
    OUTPUT_DIR / "shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP hoàn thành!")
print(importance.to_string(index=False))
print(f"\nKết quả lưu tại: {OUTPUT_DIR}")
