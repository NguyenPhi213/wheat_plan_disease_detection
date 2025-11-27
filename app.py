import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf # Cần cho việc load model Keras/TensorFlow
from tensorflow import keras

# --- 1. KHAI BÁO CẤU HÌNH VÀ HẰNG SỐ ---

# Cấu hình trang
st.set_page_config(
    page_title="Phát hiện bệnh trên cây lúa mì bằng AI",
    layout="wide",
    initial_sidebar_state="auto",
)

# Đường dẫn đến file model Keras
MODEL_PATH = "models/best_model.keras" 
LABELS = ["Healthy", "Septoria", "Mildew"]

# Chi tiết mô tả và giải pháp cho từng bệnh
disease_details = {
    "Healthy": {
        "name": "Lá khỏe mạnh",
        "color": "#2c662d",
        "description": "Lá lúa mì không có dấu hiệu bệnh.",
        "symptoms": [
            "Lá màu xanh tươi, không có đốm hay mảng lạ",
            "Cây sinh trưởng khỏe mạnh, không có dấu hiệu còi cọc"
        ],
        "treatment": [
            "Tiếp tục chăm sóc định kỳ, bón phân hợp lý",
            "Giữ đất thoáng và đủ ẩm"
        ],
        "prevention": [
            "Chọn giống khỏe mạnh",
            "Tránh tưới nước lên lá vào buổi tối"
        ],
        "solution": "Tiếp tục chăm sóc theo quy trình chuẩn, bón phân cân đối và kiểm tra sâu bệnh định kỳ."
    },
    "Septoria": {
        "name": "Bệnh đốm nâu Septoria",
        "color": "#f4a52d",
        "description": "Bệnh gây ra các đốm nâu trên lá lúa mì, làm giảm khả năng quang hợp và ảnh hưởng đến năng suất.",
        "symptoms": [
            "Xuất hiện đốm nâu trên lá",
            "Đốm to dần làm rách lá",
            "Lá khô héo ở vùng nhiễm bệnh"
        ],
        "treatment": [
            "Sử dụng thuốc bảo vệ thực vật chuyên biệt cho bệnh đốm nâu",
            "Vệ sinh đồng ruộng sạch sẽ, loại bỏ lá bệnh"
        ],
        "prevention": [
            "Chọn giống kháng bệnh",
            "Tránh để cây bị tổn thương dễ nhiễm trùng"
        ],
        "solution": "Sử dụng thuốc diệt nấm có hoạt chất Chlorothalonil hoặc Propiconazole. Cắt bỏ và tiêu hủy các lá bị nhiễm bệnh nặng để ngăn chặn sự lây lan."
    },
    "Mildew": {
        "name": "Bệnh phấn trắng (Powdery Mildew)",
        "color": "#d9534f",
        "description": "Bệnh do nấm Blumeria graminis gây ra, tạo thành lớp phấn trắng trên bề mặt lá. Bệnh phát triển mạnh trong điều kiện ẩm ướt và nhiệt độ vừa phải.",
        "symptoms": [
            "Lớp phấn trắng dạng bột trên bề mặt lá",
            "Lá chuyển vàng và héo dần",
            "Giảm khả năng quang hợp"
        ],
        "treatment": [
            "Phun thuốc diệt nấm chứa sulfur hoặc potassium bicarbonate",
            "Phun dung dịch baking soda 1% (10g/1 lít nước)"
        ],
        "prevention": [
            "Chọn giống kháng bệnh",
            "Tránh tưới nước lên lá vào buổi tối"
        ],
        "solution": "Sử dụng thuốc diệt nấm lưu huỳnh hoặc thuốc chứa các hoạt chất như Azoxystrobin. Đảm bảo thông thoáng cho vườn cây và tránh tưới nước quá nhiều vào buổi chiều tối."
    }
}

# --- 2. HÀM TẢI MÔ HÌNH VÀ TIỀN XỬ LÝ (KERAS/TENSORFLOW) ---

@st.cache_resource
def load_model():
    # Load model Keras/TensorFlow (.keras)
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        # Sử dụng tf.autograph.set_verbosity(0) để giảm bớt log khi load model
        tf.autograph.set_verbosity(0) 
        st.success("✅ Đã tải mô hình Keras/TensorFlow thành công!")
        return model
    except FileNotFoundError:
        st.error(f"❌ Lỗi: Không tìm thấy file model tại đường dẫn {MODEL_PATH}. Vui lòng kiểm tra lại!")
        return None
    except Exception as e:
        st.error(f"❌ Lỗi khi tải mô hình Keras/TensorFlow: {e}")
        return None

def transform_image(image):
    # Tiền xử lý ảnh cho Keras (Giả định đầu vào là 224x224 như DenseNet)
    image = image.resize((224, 224))
    img_array = np.array(image, dtype=np.float32)
    # Chuẩn hóa về [0, 1] (Cần thiết cho hầu hết các mô hình DL)
    img_array = img_array / 255.0 
    # Thêm batch dimension (1, 224, 224, 3)
    return np.expand_dims(img_array, axis=0) 

def predict(image, model):
    if model is None:
        return "Lỗi Model", 0.0, {label: 0 for label in LABELS}
        
    input_array = transform_image(image)
    
    # Dự đoán bằng Keras
    outputs = model.predict(input_array, verbose=0)
    probs = outputs[0] * 100 # Kết quả là xác suất %

    pred_idx = np.argmax(probs)
    pred_label = LABELS[pred_idx]
    pred_confidence = probs[pred_idx]

    all_probs = dict(zip(LABELS, probs))
    
    return pred_label, pred_confidence, all_probs

# --- 3. GIAO DIỆN CHÍNH (STREAMLIT) ---

def main():
    
    # Tải model (chỉ chạy 1 lần)
    model = load_model()
    
    st.markdown("<h1 style='color:#2c662d;'>🌿 Demo: Phát hiện bệnh trên cây lúa mì bằng AI</h1>", unsafe_allow_html=True)
    st.write("Sử dụng công nghệ trí tuệ nhân tạo để phát hiện và chẩn đoán bệnh trên lá lúa mì một cách nhanh chóng và chính xác.")

    col1, col2 = st.columns(2)

    if 'predicted_label' not in st.session_state:
         st.session_state['predicted_label'] = None
        
    with col1:
        st.subheader("Tải ảnh lá lúa mì")
        uploaded_file = st.file_uploader("Chọn ảnh lá lúa mì (JPG hoặc PNG - tối đa 10MB)", type=["jpg","jpeg","png"])

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Ảnh lá lúa mì đã tải lên", use_column_width=True)

            # Nút dự đoán
            if st.button("🔍 Dự đoán bệnh"):
                if model is not None:
                    with st.spinner("Đang phân tích ảnh..."):
                        label, confidence, conf_dict = predict(image, model)

                    # Lưu kết quả vào session_state
                    st.session_state["predicted_label"] = label
                    st.session_state["confidence"] = confidence
                    st.session_state["conf_dict"] = conf_dict
                    # Cần phải rerun để hiển thị kết quả ở cột 2
                    st.rerun()
                else:
                    st.error("Không thể dự đoán. Vui lòng kiểm tra lại file model.")

    with col2:
        if st.session_state["predicted_label"]:
            label = st.session_state["predicted_label"]
            confidence = st.session_state["confidence"]
            conf_dict = st.session_state["conf_dict"]

            detail = disease_details[label]

            # Hiển thị kết quả chính
            st.markdown(f"<div style='padding:12px; border-radius:8px; background-color:{detail['color']}; color:#fff; font-weight:700; font-size:20px;'>"
                        f"Tình trạng: {detail['name']} - Độ tin cậy: {confidence:.1f}%</div>", unsafe_allow_html=True)

            # Thanh xác suất từng bệnh
            st.markdown("### Phân tích Xác suất")
            for k in LABELS:
                p = conf_dict.get(k, 0)
                st.markdown(f"**{k}**: {p:.1f}%")
                st.progress(p / 100)
            
            # Chi tiết bệnh
            st.markdown("---")
            st.markdown(f"### 📋 Chi tiết và Giải pháp")
            st.markdown(f"**Mô tả:** {detail['description']}")

            st.markdown("**Triệu chứng:**")
            st.markdown("\n".join([f"- {s}" for s in detail["symptoms"]]))
            
            st.markdown("**Phương pháp điều trị:**")
            st.markdown("\n".join([f"- {t}" for t in detail["treatment"]]))

            st.markdown("**Biện pháp phòng ngừa:**")
            st.markdown("\n".join([f"- {p}" for p in detail["prevention"]]))
            
            st.markdown(f"**💡 Giải pháp đề xuất:** {detail['solution']}")

        else:
             st.info("Vui lòng tải ảnh lên và nhấn nút 'Dự đoán bệnh' để xem kết quả và giải pháp.")
    
    # --- Hướng dẫn sử dụng dưới cùng trang ---
    st.markdown("---")
    st.markdown("""
    <div style="display:flex; gap:30px; justify-content:center; background:#f5fff0; border:1px solid #a7d48a; padding:20px; border-radius:8px;">
        <div style="max-width:180px; text-align:center; color:#256d25; font-size:14px;">
            <div style="font-weight:700;">Bước 1</div>
            Chụp ảnh lá lúa mì rõ nét hoặc tải ảnh từ thiết bị
        </div>
        <div style="max-width:180px; text-align:center; color:#256d25; font-size:14px;">
            <div style="font-weight:700;">Bước 2</div>
            Nhấn "Dự đoán bệnh" để AI phân tích ảnh
        </div>
        <div style="max-width:180px; text-align:center; color:#256d25; font-size:14px;">
            <div style="font-weight:700;">Bước 3</div>
            Xem kết quả, chi tiết bệnh và áp dụng giải pháp khắc phục
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()