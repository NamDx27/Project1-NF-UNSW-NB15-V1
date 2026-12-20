from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

FEATURES = ["L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS"]
MODEL_CONFIGS = {
    "Baseline BCE": ("results/baseline_classweight/baseline_pytorch_model.pth", "results/baseline_classweight/standard_scaler.joblib", "joblib", "dict", 0.102537),
    "Class Weight": ("results/baseline_classweight/classweight_pytorch_model.pth", "results/baseline_classweight/standard_scaler.joblib", "joblib", "dict", 0.650487),
    "Under-sampling": ("results/resampling/undersampling_pytorch_model.pth", "results/resampling/scaler_info.pth", "torch", "dict", 0.542211),
    "Over-sampling": ("results/resampling/oversampling_pytorch_model.pth", "results/resampling/scaler_info.pth", "torch", "dict", 0.706434),
    "Focal Loss": ("results/focal_alpha_090/focal_loss/model.pth", "results/focal_alpha_090/scaler.joblib", "joblib", "state", 0.493586),
    "Cost-sensitive FN=10": ("results/cost_sensitive/cs_fn_10/model.pth", "results/cost_sensitive/scaler.joblib", "joblib", "state", 0.493404),
}

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    def forward(self, x):
        return self.linear(x).squeeze(1)


def load_all_predictors(project_root: Path):
    root = Path(project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, errors = {}, {}
    for name, (cp_rel, sc_rel, sc_type, cp_type, threshold) in MODEL_CONFIGS.items():
        cp, sp = root / cp_rel, root / sc_rel
        try:
            if not cp.is_file() or not sp.is_file():
                raise FileNotFoundError(f"Thiếu checkpoint hoặc scaler: {cp} | {sp}")
            saved = torch.load(cp, map_location=device, weights_only=False)
            if cp_type == "dict":
                if not isinstance(saved, dict) or "model_state_dict" not in saved:
                    raise ValueError("Checkpoint không có model_state_dict")
                state = saved["model_state_dict"]
                names = saved.get("feature_names")
                if names is not None and list(names) != FEATURES:
                    raise ValueError("Thứ tự feature trong checkpoint không khớp")
            else:
                state = saved
            model = LogisticRegressionModel().to(device)
            model.load_state_dict(state)
            model.eval()
            if sc_type == "joblib":
                scaler = joblib.load(sp)
                names = getattr(scaler, "feature_names_in_", None)
                if names is not None and list(names) != FEATURES:
                    raise ValueError("Thứ tự feature trong scaler không khớp")
            else:
                info = torch.load(sp, map_location="cpu", weights_only=False)
                mean = torch.as_tensor(info["mean"], dtype=torch.float32).reshape(-1).numpy()
                scale = torch.as_tensor(info["scale"], dtype=torch.float32).reshape(-1).numpy()
                names = info.get("feature_names")
                if names is not None and list(names) != FEATURES:
                    raise ValueError("Thứ tự feature trong scaler không khớp")
                if len(mean) != 10 or len(scale) != 10 or np.any(scale == 0):
                    raise ValueError("Scaler không hợp lệ")
                scaler = (mean, scale)
            models[name] = {"model": model, "scaler": scaler, "device": device, "threshold": threshold, "checkpoint": cp, "scaler_path": sp}
        except Exception as exc:
            errors[name] = str(exc)
    return models, errors


def validate_input(df):
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Thiếu đặc trưng: " + ", ".join(missing))
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError("Có giá trị thiếu hoặc không phải số trong 10 đặc trưng")
    x = values.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Dữ liệu chứa NaN/vô cực hoặc giá trị âm")
    return x


def predict_selected(models, df, selected):
    x = validate_input(df)
    result = df.copy()
    rows = []
    for name in selected:
        p = models[name]
        if isinstance(p["scaler"], tuple):
            mean, scale = p["scaler"]
            xs = ((x - mean) / scale).astype(np.float32)
        else:
            xs = p["scaler"].transform(x).astype(np.float32)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(xs), 32768):
                t = torch.from_numpy(xs[start:start+32768]).to(p["device"])
                chunks.append(torch.sigmoid(p["model"](t)).cpu().numpy())
        prob = np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)
        label = (prob >= p["threshold"]).astype(np.int64)
        result[f"{name} - P(Attack)"] = np.round(prob, 6)
        result[f"{name} - Predict"] = np.where(label == 1, "Attack", "Benign")
        rows.append({"Mô hình": name, "Threshold (Validation)": p["threshold"], "Tổng flow": len(label), "Benign": int((label == 0).sum()), "Attack": int((label == 1).sum()), "Tỷ lệ Attack": float(label.mean()) if len(label) else 0.0})
    return result, pd.DataFrame(rows)
