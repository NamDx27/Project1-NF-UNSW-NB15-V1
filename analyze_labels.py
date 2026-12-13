
import pandas as pd
from pathlib import Path

file_path = Path(
    r"E:\2026.1\Project 1\data\88695f0f620eb568_MOHANAD_A4706\data\NF-UNSW-NB15.csv"
)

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
