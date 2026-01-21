from pathlib import Path
import pandas as pd

def main():
    BASE_DIR = Path(__file__).resolve().parent.parent

    raw_path = BASE_DIR / "data" / "raw" / "diem_sinh_vien.csv"
    processed_path = BASE_DIR / "data" / "processed" / "dataset.csv"

    if not raw_path.exists():
        raise FileNotFoundError(f"Không tìm thấy DB gốc: {raw_path}")

    df = pd.read_csv(raw_path)

    required_cols = [
        "diem_tx",
        "diem_th",
        "giua_ky",
        "tl_btl",
        "diem_thi_ket_thuc"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột trong DB gốc: {missing}")

    df = df[required_cols].dropna()

    for c in required_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").clip(0, 10)

    df.dropna(inplace=True)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False, encoding="utf-8-sig")

    print("✅ Đã load DB gốc thành DB processed")
    print(f"📄 File: {processed_path}")
    print(f"📊 Số dòng: {len(df)}")
    print(df.head())

if __name__ == "__main__":
    main()
