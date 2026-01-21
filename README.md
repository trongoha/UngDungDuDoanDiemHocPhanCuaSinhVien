# Ứng dụng dự đoán điểm thi kết thúc học phần

## Giới thiệu
Đồ án xây dựng một ứng dụng Machine Learning nhằm dự đoán **điểm thi kết thúc học phần**
dựa trên điểm quá trình của sinh viên (TX, TH, giữa kỳ, BTL).

Ứng dụng hỗ trợ giảng viên và sinh viên tham khảo sớm kết quả học tập.

## Công nghệ sử dụng
- Python 3.12
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Joblib

## Thuật toán
- Linear Regression (baseline)
- Random Forest Regressor (mô hình chính)

## Dữ liệu
- Dữ liệu dạng bảng Excel/CSV
- Sinh viên tự tổng hợp và chuẩn hóa
- Không sử dụng dữ liệu cá nhân thật
- Dùng cho mục đích học tập

## Cách chạy chương trình
```bash
py -3.12 src/load_csv_db.py
py -3.12 src/train_model.py
py -3.12 -m streamlit run src/app.py
