from __future__ import annotations
# Cho phép dùng type hints linh hoạt (không ảnh hưởng logic, chỉ để code sạch hơn)

from pathlib import Path
# Path giúp xử lý đường dẫn file/folder đúng trên Windows/Mac/Linux

import pandas as pd
import numpy as np

# Chia train/test
from sklearn.model_selection import train_test_split

# Metric đánh giá sai số
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 2 thuật toán so sánh
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

import joblib
# joblib dùng để LƯU/LOAD mô hình đã train (để web dùng lại)


def rmse(y_true, y_pred):
    # RMSE = căn bậc hai của MSE (sai số bình phương trung bình)
    # RMSE càng nhỏ -> model càng tốt
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    # BASE_DIR: lấy đường dẫn gốc của project (thư mục chứa data/, models/, src/)
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Đường dẫn file dataset sau xử lý (processed)
    data_path = BASE_DIR / "data" / "processed" / "dataset.csv"

    # Thư mục lưu model
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    # Nếu chưa có folder models/ thì tạo


    # Đọc dataset
    df = pd.read_csv(data_path)

    # ✅ INPUT: các điểm đã có trước khi thi cuối kỳ (features)
    feature_cols = ["diem_tx", "diem_th", "giua_ky", "tl_btl"]

    # ✅ TARGET: thứ cần dự đoán (label/y)
    target_col = "diem_thi_ket_thuc"


    # Kiểm tra dataset có đủ cột không, tránh lỗi sai tên cột
    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột trong dataset.csv: {missing}")


    # X: dữ liệu đầu vào (4 cột điểm quá trình)
    X = df[feature_cols]

    # y: nhãn/đáp án (điểm thi kết thúc)
    y = df[target_col]


    # Chia dữ liệu: 80% train, 20% test
    # random_state=42: cố định để lần nào chạy cũng ra kết quả giống nhau
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


    # 1) Linear Regression: mô hình tuyến tính, dùng làm baseline (so sánh)
    lr = LinearRegression()
    lr.fit(X_train, y_train)       # học từ dữ liệu train
    pred_lr = lr.predict(X_test)   # dự đoán trên tập test


    # 2) Random Forest Regression: mô hình mạnh hơn, bắt quan hệ phi tuyến
    rf = RandomForestRegressor(
        n_estimators=300,          # số lượng cây (càng nhiều càng ổn định nhưng chạy lâu hơn)
        random_state=42,           # cố định kết quả
        n_jobs=-1                  # dùng tất cả CPU để train nhanh hơn
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)


    # Đánh giá mô hình bằng MAE và RMSE
    # MAE: sai số tuyệt đối trung bình (dễ hiểu: lệch trung bình bao nhiêu điểm)
    # RMSE: phạt nặng sai số lớn (quan trọng nếu có outlier)
    lr_mae, lr_rmse = mean_absolute_error(y_test, pred_lr), rmse(y_test, pred_lr)
    rf_mae, rf_rmse = mean_absolute_error(y_test, pred_rf), rmse(y_test, pred_rf)


    # In kết quả đánh giá để so sánh 2 thuật toán
    print("=== KẾT QUẢ ĐÁNH GIÁ (DỰ ĐOÁN ĐIỂM THI KẾT THÚC) ===")
    print(f"LinearReg   - MAE: {lr_mae:.3f} | RMSE: {lr_rmse:.3f}")
    print(f"RandomForest- MAE: {rf_mae:.3f} | RMSE: {rf_rmse:.3f}")


    # Chọn model tốt hơn theo RMSE (RMSE nhỏ hơn -> tốt hơn)
    best_model = rf if rf_rmse < lr_rmse else lr
    best_name = "random_forest" if best_model is rf else "linear_regression"


    # Lưu model tốt nhất -> để app.py load và predict (không train lại)
    joblib.dump(best_model, model_dir / "exam_model.joblib")


    # Lưu metadata: để app.py biết thứ tự features + thông tin model/metrics
    meta = {
        "features": feature_cols,
        "target": target_col,
        "best_model": best_name,
        "metrics": {
            "linear_regression": {"mae": float(lr_mae), "rmse": float(lr_rmse)},
            "random_forest": {"mae": float(rf_mae), "rmse": float(rf_rmse)},
        },
    }
    joblib.dump(meta, model_dir / "exam_model_meta.joblib")


    print(f"\n✅ Đã lưu model tốt nhất: {best_name} -> models/exam_model.joblib")
    print("✅ Đã lưu metadata -> models/exam_model_meta.joblib")


if __name__ == "__main__":
    # Khi chạy: py -3.12 src/train_model.py
    # Python sẽ gọi main()
    main()
