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
from project_config import RAW_DATA_PATH, ROOT_DIR

data_path = RAW_DATA_PATH

df = pd.read_csv(data_path, low_memory=False)

# 12 cột đầu vào, không bao gồm hai cột nhãn
feature_cols = [
    col for col in df.columns
    if col not in ["Label", "Attack"]
]

# Đếm số nhãn khác nhau cho mỗi bộ đặc trưng
label_counts = (
    df.groupby(feature_cols, dropna=False)[["Label", "Attack"]]
      .nunique()
)

# Những bộ đặc trưng có từ hai giá trị nhãn trở lên
conflicts = label_counts[
    (label_counts["Label"] > 1)
    | (label_counts["Attack"] > 1)
]

print("Số bộ đặc trưng có nhãn mâu thuẫn:", len(conflicts))
print("\nPhân bố số nhãn khác nhau:")
print(conflicts.value_counts().head(10))

# Xuất một số ví dụ để kiểm tra
if len(conflicts) > 0:
    conflict_index = conflicts.index

    examples = (
        df.set_index(feature_cols)
          .loc[conflict_index[:10]]
          .reset_index()
    )

    examples.to_csv(
        "conflicting_label_examples.csv",
        index=False
    )

    print("\nĐã lưu ví dụ vào conflicting_label_examples.csv")