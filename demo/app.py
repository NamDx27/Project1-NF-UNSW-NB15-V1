from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.predictor import FEATURES, DEFAULT_THRESHOLD, load_predictor, predict_dataframe

st.set_page_config(page_title="Phát hiện tấn công mạng", page_icon="🛡️", layout="wide")

# Màu của widget do .streamlit/config.toml quản lý. CSS chỉ lo bố cục và thẻ kết quả.
st.markdown("""
<style>
.block-container { max-width: 1200px; padding-top: 3.5rem; }
.verdict { border-radius: 12px; padding: 1.25rem 1.4rem; margin-bottom: 1rem; border: 2px solid; }
.verdict .name { font-size: 1.9rem; font-weight: 700; line-height: 1.2; }
.verdict .prob { font-size: 1.05rem; margin-top: .3rem; }
.attack { background: #FEF2F2; border-color: #B91C1C; color: #7F1D1D; }
.benign { background: #F0FDF4; border-color: #15803D; color: #14532D; }
.meter { position: relative; height: 14px; border-radius: 7px; background: #E2E8F0; margin: .5rem 0 1.6rem; }
.meter .fill { height: 100%; border-radius: 7px; }
.meter .mark { position: absolute; top: -5px; width: 3px; height: 24px; background: #14213D; }
.meter .label { position: absolute; top: 22px; transform: translateX(-50%); font-size: .8rem; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)

# (tên tiếng Việt, mặc định, giá trị lớn nhất, chú thích)
FIELDS = {
    "L4_SRC_PORT": ("Cổng nguồn", 51514, 65535, None),
    "L4_DST_PORT": ("Cổng đích", 80, 65535, "Ví dụ: 80 (HTTP), 443 (HTTPS), 53 (DNS)."),
    "PROTOCOL": ("Giao thức tầng 4", 6, 255, "6 = TCP, 17 = UDP, 1 = ICMP."),
    "L7_PROTO": ("Mã giao thức tầng 7", 0.0, None, "Mã ứng dụng trong dataset, có thể là số thập phân."),
    "IN_BYTES": ("Byte vào", 500, None, None),
    "OUT_BYTES": ("Byte ra", 1200, None, None),
    "IN_PKTS": ("Gói tin vào", 5, None, None),
    "OUT_PKTS": ("Gói tin ra", 8, None, None),
    "TCP_FLAGS": ("Cờ TCP", 24, 255, "Tổng các cờ: FIN 1, SYN 2, RST 4, PSH 8, ACK 16, URG 32. Ví dụ 24 = PSH + ACK."),
    "FLOW_DURATION_MILLISECONDS": ("Thời lượng flow (ms)", 1000, None, None),
}

GROUPS = {
    "Kết nối": ["L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO"],
    "Lưu lượng": ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS"],
    "Trạng thái và thời gian": ["TCP_FLAGS", "FLOW_DURATION_MILLISECONDS"],
}


@st.cache_resource(show_spinner="Đang tải model...")
def get_predictor():
    return load_predictor(PROJECT_ROOT)


def show_result(result):
    prob = float(result["Attack_Probability"].iloc[0])
    is_attack = int(result["Prediction_Label"].iloc[0]) == 1
    kind, name, color = (
        ("attack", "⚠️ Attack", "#B91C1C") if is_attack else ("benign", "✅ Benign", "#15803D")
    )
    fill = min(max(prob, 0.0), 1.0) * 100
    mark = DEFAULT_THRESHOLD * 100
    st.markdown(f"""
<div class="verdict {kind}"><div class="name">{name}</div>
<div class="prob">Xác suất Attack: <b>{prob:.2%}</b></div></div>
<div class="meter"><div class="fill" style="width:{fill:.2f}%;background:{color}"></div>
<div class="mark" style="left:{mark:.2f}%"></div>
<div class="label" style="left:{mark:.2f}%">Ngưỡng {mark:.2f}%</div></div>
""", unsafe_allow_html=True)


st.title("Phát hiện tấn công mạng")
st.caption("Phân loại network flow thành Benign hoặc Attack · NF-UNSW-NB15")

try:
    predictor = get_predictor()
except Exception as exc:
    st.error("Không tải được model hoặc scaler. Hãy kiểm tra thư mục results/resampling.")
    st.exception(exc)
    st.stop()

manual_tab, csv_tab, info_tab = st.tabs(["Một flow", "Nhiều flow (CSV)", "Về mô hình"])

with manual_tab:
    form_col, result_col = st.columns([3, 2], gap="large")
    with form_col, st.form("manual_form"):
        values = {}
        for title, features in GROUPS.items():
            st.markdown(f"**{title}**")
            columns = st.columns(2)
            for i, feature in enumerate(features):
                label, default, maximum, help_text = FIELDS[feature]
                is_float = isinstance(default, float)
                number = float if is_float else int
                values[feature] = columns[i % 2].number_input(
                    label,
                    min_value=number(0),
                    max_value=None if maximum is None else number(maximum),
                    value=default,
                    step=number(1),
                    format="%.3f" if is_float else "%d",
                    help=f"{help_text or ''} Tên cột: {feature}".strip(),
                )
        submitted = st.form_submit_button("Dự đoán", type="primary", width="stretch")

    if submitted:
        try:
            st.session_state.manual = predict_dataframe(
                predictor, pd.DataFrame([values], columns=FEATURES))
        except Exception as exc:
            st.session_state.pop("manual", None)
            result_col.error(str(exc))

    with result_col:
        if "manual" in st.session_state:
            show_result(st.session_state.manual)
            with st.expander("Dữ liệu của lần dự đoán này"):
                row = st.session_state.manual[FEATURES].iloc[0]
                st.dataframe(pd.DataFrame(
                    {"Đặc trưng": FEATURES, "Giá trị": row.values}),
                    hide_index=True, width="stretch")
        else:
            st.info("Nhập thông số ở bên trái rồi bấm **Dự đoán**.")

with csv_tab:
    template = pd.DataFrame([{f: FIELDS[f][1] for f in FEATURES}])
    st.write("File CSV cần đủ 10 cột đặc trưng. Cột thừa sẽ được bỏ qua.")
    st.download_button("Tải CSV mẫu", template.to_csv(index=False).encode("utf-8-sig"),
                       "network_flows_template.csv", "text/csv")
    uploaded = st.file_uploader("Chọn file CSV", type=["csv"])

    if uploaded is None:
        st.session_state.pop("batch", None)
    else:
        try:
            data = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in data.columns]
            if missing:
                st.error("Thiếu cột: " + ", ".join(missing))
            elif data.empty:
                st.warning("CSV không có bản ghi.")
            elif len(data) > 200_000:
                st.error("File vượt quá 200.000 bản ghi. Hãy chia nhỏ file.")
            else:
                st.caption(f"{len(data):,} bản ghi. Xem trước 5 dòng đầu:")
                st.dataframe(data[FEATURES].head(), hide_index=True, width="stretch")
                if st.button("Dự đoán cả file", type="primary"):
                    with st.spinner("Đang dự đoán..."):
                        st.session_state.batch = (
                            uploaded.file_id, predict_dataframe(predictor, data[FEATURES]))

                # Giữ kết quả khi đổi bộ lọc hoặc bấm tải xuống
                saved = st.session_state.get("batch")
                if saved and saved[0] == uploaded.file_id:
                    result = saved[1]
                    total = len(result)
                    attacks = int(result["Prediction_Label"].sum())
                    st.subheader("Kết quả")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Tổng flow", f"{total:,}", border=True)
                    c2.metric("Benign", f"{total - attacks:,}", border=True)
                    c3.metric("Attack", f"{attacks:,}", border=True)
                    c4.metric("Tỷ lệ Attack", f"{attacks / total:.1%}", border=True)

                    view = result.copy()
                    view.insert(0, "Dòng", range(1, total + 1))
                    if st.toggle("Chỉ hiện các flow Attack"):
                        view = view[view["Prediction_Label"] == 1]
                    st.caption("Sắp xếp theo xác suất Attack, hiển thị tối đa 1.000 dòng.")
                    top = view.sort_values("Attack_Probability", ascending=False).head(1000)
                    st.dataframe(
                        top[["Dòng", "Prediction", "Attack_Probability", *FEATURES]],
                        hide_index=True, width="stretch",
                        column_config={
                            "Prediction": "Dự đoán",
                            "Attack_Probability": st.column_config.ProgressColumn(
                                "Xác suất Attack", min_value=0.0, max_value=1.0, format="%.4f"),
                        })
                    st.download_button(
                        "Tải toàn bộ kết quả",
                        result.to_csv(index=False).encode("utf-8-sig"),
                        "nf_unsw_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Không xử lý được CSV: {exc}")

with info_tab:
    st.markdown(f"""
- **Bài toán:** phân loại nhị phân Benign (0) / Attack (1).
- **Mô hình:** Logistic Regression (PyTorch), huấn luyện với Random Over-sampling.
- **Đầu vào:** 10 đặc trưng số của NF-UNSW-NB15.
- **Tiền xử lý:** StandardScaler đã fit trên tập Train gốc.
- **Ngưỡng:** {DEFAULT_THRESHOLD:.6f}, chọn trên tập Validation.
- **Checkpoint:** `{predictor["checkpoint_path"].relative_to(PROJECT_ROOT).as_posix()}`
""")
    st.warning("Đây là demo offline, không phải hệ thống giám sát mạng trực tiếp. "
               "Xác suất dự đoán chưa được hiệu chuẩn thành xác suất rủi ro.")

st.divider()
st.caption("Project 1 · Rare Network Attack Detection · HUST")
