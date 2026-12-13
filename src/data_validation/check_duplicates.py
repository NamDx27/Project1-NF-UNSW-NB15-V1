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
from project_config import RAW_DATA_PATH

data_path = RAW_DATA_PATH

df = pd.read_csv(data_path, low_memory=False)

print("Tổng số dòng:", len(df))
print("Số dòng trùng hoàn toàn:", df.duplicated().sum())
print("Số dòng trùng theo đặc trưng, bỏ qua nhãn:",
      df.drop(columns=["Label", "Attack"]).duplicated().sum())

print("\nSố giá trị khác nhau của từng cột:")
print(df.nunique().sort_values())