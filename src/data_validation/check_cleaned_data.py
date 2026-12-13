from pathlib import Path
import sys

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "project_config.py").is_file()),
    Path(__file__).resolve().parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pathlib import Path
from project_config import PROCESSED_DATA_PATH

file_path = PROCESSED_DATA_PATH

df = pd.read_csv(file_path)

print("===== TỔNG QUAN DỮ LIỆU =====")
print("Số dòng:", len(df))
print("Số cột:", len(df.columns))
print("Các cột:", df.columns.tolist())

print("\n===== KIỂM TRA CHẤT LƯỢNG =====")
print("Giá trị thiếu:", df.isna().sum().sum())
print("Bản ghi trùng hoàn toàn:", df.duplicated().sum())

print("\n===== PHÂN BỐ LABEL =====")
counts = df["Label"].value_counts().sort_index()
percentages = df["Label"].value_counts(
    normalize=True
).sort_index() * 100

print(pd.DataFrame({
    "So_luong": counts,
    "Ty_le_percent": percentages.round(4)
}))

print("\n===== PHÂN BỐ ATTACK =====")
print(df["Attack"].value_counts(dropna=False))

print("\n===== KIỂM TRA KIỂU DỮ LIỆU =====")
print(df.dtypes)