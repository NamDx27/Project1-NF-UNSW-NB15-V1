import pandas as pd

# Đọc dữ liệu gốc
df = pd.read_csv(
    r"E:\2026.1\Project 1\data\88695f0f620eb568_MOHANAD_A4706\data\NF-UNSW-NB15.csv"
)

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
df_clean.to_csv("NF-UNSW-NB15_deduplicated.csv", index=False)