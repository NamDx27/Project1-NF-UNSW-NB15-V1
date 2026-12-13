
from pathlib import Path
import pandas as pd

# 1. Đọc dataset
data_path = Path(
    r"E:\2026.1\Project 1\data"
    r"\88695f0f620eb568_MOHANAD_A4706\data"
    r"\NF-UNSW-NB15.csv"
)

df = pd.read_csv(data_path, low_memory=False)

print("Đã đọc dataset:", df.shape)

# 2. Lấy 12 cột đặc trưng, bỏ 2 cột nhãn
feature_cols = [
    c for c in df.columns
    if c not in ["Label", "Attack"]
]

# 3. Đếm số nhãn khác nhau của từng bộ đặc trưng
label_counts = (
    df.groupby(feature_cols, dropna=False)[["Label", "Attack"]]
      .nunique()
)

# 4. Tìm các bộ đặc trưng có nhãn không nhất quán
conflicts = label_counts[
    (label_counts["Label"] > 1)
    | (label_counts["Attack"] > 1)
]

print("\nSố bộ đặc trưng mâu thuẫn:", len(conflicts))
print(
    "Số bộ có Label mâu thuẫn:",
    (conflicts["Label"] > 1).sum()
)
print(
    "Số bộ có Attack mâu thuẫn:",
    (conflicts["Attack"] > 1).sum()
)

feature_cols = [
    c for c in df.columns
    if c not in ["Label", "Attack"]
]

# Đếm số lần xuất hiện của mỗi bộ đặc trưng
group_sizes = df.groupby(
    feature_cols,
    dropna=False
).size()

print("Số bộ đặc trưng xuất hiện nhiều hơn 1 lần:",
      (group_sizes > 1).sum())

print("Số bộ đặc trưng xuất hiện từ 3 lần trở lên:",
      (group_sizes >= 3).sum())

print("\nCác loại Attack thường gặp trong nhóm mâu thuẫn:")

conflict_rows = df.merge(
    conflicts.reset_index()[feature_cols],
    on=feature_cols,
    how="inner"
)

print(
    conflict_rows["Attack"]
    .value_counts()
    .head(10)
)
# conflicts và df phải được tạo từ các bước trước

conflict_keys = conflicts.reset_index()[feature_cols]

examples = df.merge(
    conflict_keys,
    on=feature_cols,
    how="inner"
)

# Xem 5 bộ đặc trưng mâu thuẫn đầu tiên
shown = 0

for _, group in examples.groupby(feature_cols, dropna=False):
    print("\nSố dòng trong nhóm:", len(group))
    print(group[["Label", "Attack"]].to_string(index=False))

    shown += 1
    if shown == 5:
        break