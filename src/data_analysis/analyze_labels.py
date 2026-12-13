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
from project_config import RAW_DATA_PATH

file_path = RAW_DATA_PATH

print("File tồn tại:", file_path.is_file())

if not file_path.is_file():
    print("Hãy kiểm tra lại tên file và phần mở rộng.")
else:
    df = pd.read_csv(
        file_path,
        usecols=["Label", "Attack"],
        low_memory=False
    )

    print("Tổng số dòng:", len(df))

    print("\nPhân bố Label:")
    print(df["Label"].value_counts(dropna=False))

    print("\nPhân bố Attack:")
    print(df["Attack"].value_counts(dropna=False))
