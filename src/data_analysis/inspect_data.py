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
from project_config import DATA_DIR

files = sorted(DATA_DIR.rglob("*.csv")) if DATA_DIR.exists() else []

if not files:
    print(f"Không tìm thấy file CSV trong thư mục: {DATA_DIR}")
else:
    print(f"Tìm thấy {len(files)} file CSV trong {DATA_DIR}\n")

    for file in files:
        print("=" * 70)
        print("File:", file)
        print(f"Dung lượng: {file.stat().st_size / (1024**2):.2f} MB")

        try:
            df = pd.read_csv(file, nrows=5, low_memory=False)
            print("\nSố cột:", len(df.columns))
            print("\nTên các cột:")
            print(df.columns.tolist())
            print("\n5 dòng mẫu:")
            print(df.head().to_string(index=False))
            candidates = [
                col for col in df.columns
                if any(key in col.lower() for key in ["label", "attack", "category"])
            ]
            print("\nCác cột có khả năng là nhãn:", candidates)
        except Exception as error:
            print("Lỗi khi đọc file:", error)
        print()
