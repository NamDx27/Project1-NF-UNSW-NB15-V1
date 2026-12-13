
from pathlib import Path
import pandas as pd

data_path = Path(
    r"E:\2026.1\Project 1\data"
    r"\88695f0f620eb568_MOHANAD_A4706\data"
    r"\NF-UNSW-NB15.csv"
)

df = pd.read_csv(data_path, low_memory=False)

numeric_cols = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS",
]

print("THỐNG KÊ ĐẶC TRƯNG SỐ")
print(
    df[numeric_cols]
    .describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99])
    .T
    .round(2)
    .to_string()
)

print("\nSỐ GIÁ TRỊ BẰNG 0")
print((df[numeric_cols] == 0).sum().to_string())

print("\nSỐ GIÁ TRỊ ÂM")
print((df[numeric_cols] < 0).sum().to_string())


import pandas as pd

col = "FLOW_DURATION_MILLISECONDS"

print("10 giá trị lớn nhất:")
print(df[col].nlargest(10).to_string(index=False))

print("\nCác giá trị từ 4.294.000 ms trở lên:")
extreme = df[df[col] >= 4_294_000]

print("Số dòng:", len(extreme))
print(
    extreme.groupby(["Label", "Attack"])
    .size()
    .sort_values(ascending=False)
    .head(20)
)

import pandas as pd

col = "FLOW_DURATION_MILLISECONDS"

# Phân bố các giá trị thời lượng lớn nhất
extreme = df[df[col] >= 4_294_000]

print("Số dòng:", len(extreme))
print("\nCác giá trị thời lượng phổ biến nhất:")
print(extreme[col].value_counts().head(15))

# Chia thời lượng thành các khoảng để khảo sát
bins = [-1, 0, 10, 100, 1_000, 10_000,
        100_000, 1_000_000, float("inf")]

labels = [
    "0",
    "(0, 10]",
    "(10, 100]",
    "(100, 1k]",
    "(1k, 10k]",
    "(10k, 100k]",
    "(100k, 1M]",
    ">1M"
]

df["duration_group"] = pd.cut(
    df[col],
    bins=bins,
    labels=labels
)

print("\nPhân bố Label theo khoảng thời lượng:")
print(pd.crosstab(
    df["duration_group"],
    df["Label"],
    normalize="index"
).mul(100).round(2))
