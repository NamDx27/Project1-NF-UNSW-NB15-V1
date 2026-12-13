
from pathlib import Path
import pandas as pd

# Sửa thành đường dẫn thư mục chứa dataset của bạn
DATA_DIR = Path(r"E:\2026.1\Project 1")

files = list(DATA_DIR.rglob("*.csv"))

if not files:
    print("Không tìm thấy file CSV trong thư mục.")
else:
    print(f"Tìm thấy {len(files)} file CSV\n")

    for file in files:
        print("=" * 70)
        print("File:", file.name)
        print(f"Dung lượng: {file.stat().st_size / (1024**2):.2f} MB")

        try:
            # Chỉ đọc 5 dòng đầu để kiểm tra cấu trúc
            df = pd.read_csv(file, nrows=5, low_memory=False)

            print("\nSố cột:", len(df.columns))
            print("\nTên các cột:")
            print(df.columns.tolist())

            print("\n5 dòng mẫu:")
            print(df.head().to_string(index=False))

            # Tìm các cột có khả năng chứa nhãn
            candidates = [
                col for col in df.columns
                if any(key in col.lower()
                       for key in ["label", "attack", "category"])
            ]

            print("\nCác cột có khả năng là nhãn:", candidates)

        except Exception as e:
            print("Lỗi khi đọc file:", e)

        print()
