from pathlib import Path
import sys

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "project_config.py").is_file()),
    Path(__file__).resolve().parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from project_config import RAW_DATA_PATH, PROCESSED_DATA_PATH

# Đọc dữ liệu gốc
df = pd.read_csv(RAW_DATA_PATH)

print("Số bản ghi ban đầu:", len(df))

# Thống kê nhãn trước khi xử lý
print("\nPhân bố Label trước khi xử lý:")
print(df["Label"].value_counts())

# Đếm bản ghi trùng hoàn toàn
duplicate_count = df.duplicated().sum()
print("\nSố bản ghi trùng hoàn toàn:", duplicate_count)

# Loại bỏ các bản ghi trùng hoàn toàn
df_clean = df.drop_duplicates().copy()

print("\nSố bản ghi sau khi xử lý:", len(df_clean))
print("Số bản ghi đã loại bỏ:", len(df) - len(df_clean))

# Kiểm tra lại phân bố nhãn
print("\nPhân bố Label sau khi xử lý:")
print(df_clean["Label"].value_counts())

print("\nTỷ lệ Label sau khi xử lý:")
print(df_clean["Label"].value_counts(normalize=True) * 100)

# Lưu thành file mới, không ghi đè file gốc
PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
df_clean.to_csv(PROCESSED_DATA_PATH, index=False)