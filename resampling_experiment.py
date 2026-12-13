
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import joblib

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


# ==================================================
# 1. CAU HINH
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "NF-UNSW-NB15_deduplicated.csv"

SPLIT_PATH = (
    BASE_DIR
    / "class_weight_results"
    / "split_indices.npz"
)

OUTPUT_DIR = BASE_DIR / "resampling_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ==================================================
# 2. KIEM TRA FILE
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay dataset: {DATA_PATH}")

if not SPLIT_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay split file: {SPLIT_PATH}")


# ==================================================
# 3. DOC DU LIEU
# ==================================================

print("Dang doc dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

y = df["Label"].astype(np.int32)

X = df.drop(
    columns=[
        "Label",
        "Attack",
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR"
    ]
)

# Kiem tra du lieu dau vao
if X.isnull().any().any():
    raise ValueError("Du lieu co gia tri thieu.")

if not all(pd.api.types.is_numeric_dtype(c) for c in X.dtypes):
    raise ValueError("Tat ca features phai la du lieu so.")

feature_names = X.columns.to_numpy()

# Chuyen sang float32 de tiet kiem bo nho
X = X.to_numpy(dtype=np.float32)
y = y.to_numpy(dtype=np.int32)

print("Number of features:", X.shape[1])

print("\nPhan bo nhan ban dau:")
print(pd.Series(y).value_counts().sort_index())


# ==================================================
# 4. DOC CHI SO CHIA DU LIEU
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

# Kiem tra cac tap khong bi rong
if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
    raise ValueError("Mot trong cac tap Train/Validation/Test bi rong.")

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

print("\nKich thuoc cac tap:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", len(test_idx))


# ==================================================
# 5. HAM THONG KE PHAN BO
# ==================================================

def show_distribution(name, labels):

    counts = pd.Series(labels).value_counts().sort_index()

    total = len(labels)

    print(f"\n{name}")
    print("-" * 40)

    for label, count in counts.items():

        class_name = "Benign" if label == 0 else "Attack"

        print(
            f"{class_name}: {count:,} "
            f"({count / total * 100:.2f}%)"
        )

    print("Total:", f"{total:,}")


show_distribution("TRAIN ORIGINAL", y_train)


# ==================================================
# 6. TAO CAC TAP DU LIEU THI NGHIEM
# ==================================================

experiments = {}

# E1: Du lieu goc
experiments["Original"] = (X_train, y_train)

# E2: Random Undersampling
print("\nDang thuc hien Random Undersampling...")

under_sampler = RandomUnderSampler(
    sampling_strategy=1.0,
    random_state=RANDOM_STATE
)

X_under, y_under = under_sampler.fit_resample(
    X_train,
    y_train
)

experiments["Undersampling"] = (X_under, y_under)

# E3: Random Oversampling
print("\nDang thuc hien Random Oversampling...")

over_sampler = RandomOverSampler(
    sampling_strategy=1.0,
    random_state=RANDOM_STATE
)

X_over, y_over = over_sampler.fit_resample(
    X_train,
    y_train
)

experiments["Oversampling"] = (X_over, y_over)


# ==================================================
# 7. LUU CAC TAP TRAIN SAU KHI XU LY
# ==================================================

for name, (X_resampled, y_resampled) in experiments.items():

    safe_name = name.lower()

    np.savez_compressed(
        OUTPUT_DIR / f"{safe_name}_train.npz",
        X=X_resampled,
        y=y_resampled,
        feature_names=feature_names
    )

    show_distribution(
        f"TRAIN AFTER {name.upper()}",
        y_resampled
    )


# ==================================================
# 8. HAM HUAN LUYEN VA DANH GIA
# ==================================================

def train_and_evaluate(name, X_fit, y_fit):

    print("\n" + "=" * 60)
    print(f"TRAINING: {name.upper()}")
    print("=" * 60)

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            class_weight=None,
            max_iter=300,
            solver="lbfgs",
            random_state=RANDOM_STATE
        ))
    ])

    start_time = time.time()

    model.fit(X_fit, y_fit)

    training_time = time.time() - start_time

    print(f"Training time: {training_time:.2f} seconds")

    # Validation prediction
    y_pred = model.predict(X_val)

    y_score = model.predict_proba(X_val)[:, 1]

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

    # Confusion matrix
    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Metrics
    ap = average_precision_score(y_val, y_score)

    roc = roc_auc_score(y_val, y_score)

    print("\nCLASSIFICATION REPORT")
    print(report_text)

    print("CONFUSION MATRIX")
    print(cm)

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print(f"\nAverage Precision: {ap:.4f}")
    print(f"ROC-AUC: {roc:.4f}")

    # Save model
    model_dir = OUTPUT_DIR / name.lower()
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        model_dir / "model.joblib"
    )

    # Save metrics
    results = {
        "model": name,
        "evaluation_set": "Validation",
        "train_samples": int(len(y_fit)),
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

        f.write(f"MODEL: {name}\n\n")
        f.write(report_text)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
        f.write(f"\n\nAverage Precision: {ap:.4f}")
        f.write(f"\nROC-AUC: {roc:.4f}")

    return {
        "Model": name,
        "Train samples": len(y_fit),
        "Attack Precision": report_dict["Attack"]["precision"],
        "Attack Recall": report_dict["Attack"]["recall"],
        "Attack F1": report_dict["Attack"]["f1-score"],
        "Average Precision": ap,
        "ROC-AUC": roc,
        "FP": fp,
        "FN": fn
    }


# ==================================================
# 9. CHAY CAC THI NGHIEM
# ==================================================

all_results = []

for name, (X_fit, y_fit) in experiments.items():

    result = train_and_evaluate(
        name,
        X_fit,
        y_fit
    )

    all_results.append(result)


# ==================================================
# 10. TONG HOP KET QUA
# ==================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "comparison_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nDa hoan thanh cac thi nghiem.")
print("Output directory:", OUTPUT_DIR.resolve())
