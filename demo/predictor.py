from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FEATURES = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES",
    "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS",
]
DEFAULT_THRESHOLD = 0.706434


class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


def find_artifact(project_root: Path, filename: str) -> Path:
    candidates = [
        project_root / "results" / "resampling" / filename,
        project_root / "results" / "resampling_pytorch_results" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Không tìm thấy {filename}. Đã kiểm tra: " +
        " | ".join(str(p) for p in candidates)
    )


def load_predictor(project_root: Path):
    project_root = Path(project_root)
    checkpoint_path = find_artifact(project_root, "oversampling_pytorch_model.pth")
    scaler_path = find_artifact(project_root, "scaler_info.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    scaler_info = torch.load(scaler_path, map_location="cpu", weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint không chứa model_state_dict.")
    saved_features = checkpoint.get("feature_names")
    if saved_features is not None and list(saved_features) != FEATURES:
        raise ValueError("Thứ tự feature trong checkpoint không khớp.")
    scaler_features = scaler_info.get("feature_names")
    if scaler_features is not None and list(scaler_features) != FEATURES:
        raise ValueError("Thứ tự feature trong scaler không khớp.")

    mean = torch.as_tensor(scaler_info["mean"], dtype=torch.float32).reshape(-1)
    scale = torch.as_tensor(scaler_info["scale"], dtype=torch.float32).reshape(-1)
    if mean.numel() != 10 or scale.numel() != 10 or torch.any(scale == 0):
        raise ValueError("Scaler không hợp lệ: cần 10 mean/scale khác 0.")

    model = LogisticRegressionModel(input_dim=10).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return {
        "model": model, "device": device, "mean": mean, "scale": scale,
        "checkpoint_path": checkpoint_path, "scaler_path": scaler_path,
    }


def predict_dataframe(predictor, dataframe: pd.DataFrame) -> pd.DataFrame:
    missing = [f for f in FEATURES if f not in dataframe.columns]
    if missing:
        raise ValueError("Thiếu đặc trưng: " + ", ".join(missing))

    values = dataframe[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        bad = values.columns[values.isna().any()].tolist()
        raise ValueError("Có giá trị thiếu hoặc không phải số ở: " + ", ".join(bad))

    x = values.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Dữ liệu chứa NaN hoặc vô cực.")
    if np.any(x < 0):
        raise ValueError("Các đặc trưng network flow không được âm.")

    mean = predictor["mean"].numpy()
    scale = predictor["scale"].numpy()
    x_scaled = ((x - mean) / scale).astype(np.float32)

    with torch.inference_mode():
        tensor = torch.from_numpy(x_scaled).to(predictor["device"])
        logits = predictor["model"](tensor).squeeze(1)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    labels = (probabilities >= DEFAULT_THRESHOLD).astype(np.int64)
    result = dataframe.copy()
    result["Attack_Probability"] = probabilities
    result["Prediction_Label"] = labels
    result["Prediction"] = np.where(labels == 1, "Attack", "Benign")
    return result
