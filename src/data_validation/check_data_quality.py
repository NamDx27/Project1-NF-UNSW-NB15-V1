from pathlib import Path
import sys

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "project_config.py").is_file()),
    Path(__file__).resolve().parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from pathlib import Path
import pandas as pd
import numpy as np
from project_config import RAW_DATA_PATH

file_path = RAW_DATA_PATH
print("Dataset:", file_path.name)
print(f"Dung lượng: {file_path.stat().st_size / 1024**2:.2f} MB")

# Đọc header để kiểm tra cấu trúc
header = pd.read_csv(file_path, nrows=0)
columns = header.columns.tolist()

print("\nSố cột:", len(columns))
print("Tên cột:")
for col in columns:
    print("-", col)

# Thống kê toàn bộ dữ liệu theo từng chunk
missing = pd.Series(0, index=columns, dtype="int64")
infinite = pd.Series(0, index=columns, dtype="int64")
label_counts = {}
attack_counts = {}
dtypes = {}
total_rows = 0

for chunk in pd.read_csv(file_path, chunksize=100_000):
    total_rows += len(chunk)

    missing += chunk.isna().sum()

    numeric = chunk.select_dtypes(include="number")
    if not numeric.empty:
        counts = np.isinf(numeric.to_numpy()).sum(axis=0)
        for col, count in zip(numeric.columns, counts):
            infinite[col] += int(count)

    for col in chunk.columns:
        dtypes[col] = str(chunk[col].dtype)

    for col, counter in [
        ("Label", label_counts),
        ("Attack", attack_counts),
    ]:
        if col in chunk.columns:
            values = chunk[col].value_counts(dropna=False)
            for value, count in values.items():
                key = str(value)
                counter[key] = counter.get(key, 0) + int(count)

print("\nTỔNG SỐ DÒNG:", total_rows)

print("\nKIỂU DỮ LIỆU:")
for col in columns:
    print(f"{col}: {dtypes.get(col, 'unknown')}")

print("\nGIÁ TRỊ THIẾU:")
print(missing[missing > 0].to_string()
      if (missing > 0).any() else "Không có")

print("\nGIÁ TRỊ VÔ HẠN:")
print(infinite[infinite > 0].to_string()
      if (infinite > 0).any() else "Không có")

for name, counts in [
    ("Label", label_counts),
    ("Attack", attack_counts),
]:
    if counts:
        print(f"\nPHÂN BỐ {name}:")
        result = pd.DataFrame({
            "Samples": counts
        })
        result["Percentage (%)"] = (
            result["Samples"] / total_rows * 100
        )
        print(result.sort_values(
            "Samples", ascending=False
        ).round(4).to_string())

print("\nHoàn thành kiểm tra dataset.")
