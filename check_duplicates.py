from pathlib import Path
import pandas as pd

data_path = Path(
    r"E:\Pyth"
)

df = pd.read_csv(data_path, low_memory=False)

print("Tổng số dòng:", len(df))
print("Số dòng trùng hoàn toàn:", df.duplicated().sum())
print("Số dòng trùng theo đặc trưng, bỏ qua nhãn:",
      df.drop(columns=["Label", "Attack"]).duplicated().sum())

print("\nSố giá trị khác nhau của từng cột:")
print(df.nunique().sort_values())