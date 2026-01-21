from pathlib import Path
import pandas as pd
import joblib
import streamlit as st

# ======================================================
# 1) Các hàm quy đổi: điểm số -> điểm chữ / xếp loại / thang 4
# Mục đích: HIỂN THỊ cho người dùng dễ hiểu (tham khảo)
# ======================================================
def diem_chu(score):
    # Quy đổi thang 10 -> điểm chữ
    if score >= 8.5: return "A"
    if score >= 7.0: return "B"
    if score >= 5.5: return "C"
    if score >= 4.0: return "D"
    return "F"

def xep_loai(letter):
    # Quy đổi điểm chữ -> xếp loại tiếng Việt
    return {
        "A": "Giỏi",
        "B": "Khá",
        "C": "Trung bình",
        "D": "Yếu",
        "F": "Kém"
    }.get(letter, "Khác")

def thang_diem_4(letter):
    # Quy đổi điểm chữ -> thang điểm 4
    return {
        "A": 4.0,
        "B": 3.0,
        "C": 2.0,
        "D": 1.0,
        "F": 0.0
    }.get(letter, 0.0)


# ======================================================
# 2) Hàm tính điểm tổng kết (tham khảo)
# Lưu ý: mục tiêu chính vẫn là DỰ ĐOÁN ĐIỂM THI KẾT THÚC
# ======================================================
def tinh_tong_ket(tx, th, gk, btl, thi):
    # Công thức tham khảo (có thể thay đổi theo môn/trường)
    # TX 20% + TH 20% + GK 20% + BTL 10% + Thi 30%
    return round(
        0.2*tx + 0.2*th + 0.2*gk + 0.1*btl + 0.3*thi,
        1
    )


# ======================================================
# 3) Cấu hình đường dẫn & load model
# ======================================================
BASE_DIR = Path(__file__).resolve().parent.parent
# BASE_DIR = thư mục gốc project (chứa data/, models/, src/)

MODEL_PATH = BASE_DIR / "models" / "exam_model.joblib"
META_PATH  = BASE_DIR / "models" / "exam_model_meta.joblib"
# MODEL_PATH: file mô hình đã train
# META_PATH : metadata (đặc biệt là thứ tự features)

@st.cache_resource
def load_model():
    # Cache để load model 1 lần, tránh load lại khi bấm nút/rerun
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_meta():
    # Cache metadata (features, target, metrics...)
    return joblib.load(META_PATH)


# ======================================================
# 4) Cấu hình trang Streamlit
# ======================================================
st.set_page_config(
    page_title="Dự đoán điểm thi kết thúc",
    page_icon=" ",          # không dùng icon theo yêu cầu
    layout="centered"
)

st.title(" Dự đoán điểm thi kết thúc học phần")
st.caption(
    "Nhập điểm quá trình (TX, TH, Giữa kỳ, BTL) → "
    "Hệ thống dự đoán **điểm thi kết thúc**. "
    "Điểm tổng kết/điểm chữ chỉ mang tính tham khảo."
)

# Nếu chưa có model, dừng và báo lỗi để người dùng biết phải train
if not MODEL_PATH.exists():
    st.error("❌ Chưa có model. Hãy chạy: py -3.12 src/train_model.py")
    st.stop()

# Load model + meta
model = load_model()
meta = load_meta()
features = meta["features"]
# features là danh sách cột input đúng thứ tự (rất quan trọng khi predict)


# ======================================================
# 5) Giao diện nhập điểm
# ======================================================
st.subheader(" Nhập điểm quá trình (trước khi thi)")

col1, col2 = st.columns(2)
# Chia màn hình thành 2 cột cho gọn đẹp

with col1:
    # number_input: giới hạn 0-10, mặc định 7.0, bước 0.1
    diem_tx = st.number_input("Điểm thường xuyên (TX)", 0.0, 10.0, 7.0, 0.1)
    diem_th = st.number_input("Điểm thực hành (TH)", 0.0, 10.0, 7.0, 0.1)

with col2:
    giua_ky = st.number_input("Điểm giữa kỳ", 0.0, 10.0, 6.5, 0.1)
    tl_btl  = st.number_input("Điểm tiểu luận / BTL", 0.0, 10.0, 7.0, 0.1)

st.divider()  # kẻ đường phân cách


# ======================================================
# 6) Khi bấm nút -> dự đoán
# ======================================================
if st.button(" Dự đoán điểm thi kết thúc", use_container_width=True):

    # Tạo DataFrame đúng format scikit-learn
    # columns=features để đảm bảo thứ tự cột y hệt lúc train
    X = pd.DataFrame(
        [[diem_tx, diem_th, giua_ky, tl_btl]],
        columns=features
    )

    # model.predict(X) trả ra mảng; lấy phần tử đầu [0]
    diem_thi = round(float(model.predict(X)[0]), 1)

    # Chặn phạm vi 0-10 để kết quả hợp lý
    diem_thi = max(0.0, min(10.0, diem_thi))

    # Qua môn theo quy định: điểm thi >= 4 là đậu, <4 là rớt
    ket_qua = "Đậu" if diem_thi >= 4.0 else "Rớt"

    # Tính tổng kết (tham khảo) dựa trên điểm thi dự đoán
    tong_ket = tinh_tong_ket(diem_tx, diem_th, giua_ky, tl_btl, diem_thi)

    # Quy đổi điểm chữ theo tổng kết
    letter = diem_chu(tong_ket)

    # Hiển thị trạng thái
    st.success(" Dự đoán hoàn tất")

    # 3 cột kết quả chính
    c1, c2, c3 = st.columns(3)
    c1.metric(" Điểm thi (dự đoán)", diem_thi)
    c2.metric(" Tổng kết (tham khảo)", tong_ket)
    c3.metric(" Qua môn", ket_qua)

    # 3 cột quy đổi
    c4, c5, c6 = st.columns(3)
    c4.metric("Điểm chữ", letter)
    c5.metric("Xếp loại", xep_loai(letter))
    c6.metric("Thang điểm 4", thang_diem_4(letter))

    # Ghi chú rõ: model chỉ dự đoán điểm thi, phần còn lại là tham khảo
    st.info(" Lưu ý: Mô hình dự đoán **điểm thi kết thúc**, các thông tin còn lại chỉ để tham khảo.")
