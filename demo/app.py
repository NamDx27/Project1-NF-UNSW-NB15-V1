from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from demo.predictor import FEATURES, MODEL_CONFIGS, load_all_predictors, predict_selected

st.set_page_config(page_title="Phát hiện tấn công mạng", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.block-container{max-width:1320px;padding-top:2.4rem}
.hero{padding:1.2rem 1.4rem;border-radius:14px;background:#FFF1F2;border:1px solid #FECDD3;margin-bottom:1rem}
.hero h1{color:#9F1239 !important;margin:0}
.hero p{color:#3F3F46 !important;margin:.35rem 0 0}
.hero a{color:#9F1239 !important}
.verdict{border-radius:10px;padding:1rem;border:1px solid;margin-bottom:.55rem}
.attack{background:#FEF2F2;border-color:#B91C1C;color:#7F1D1D}
.benign{background:#F0FDF4;border-color:#15803D;color:#14532D}
</style>""", unsafe_allow_html=True)

FIELDS = {
 "L4_SRC_PORT":("Cổng nguồn",51514,65535,None), "L4_DST_PORT":("Cổng đích",80,65535,"80 HTTP, 443 HTTPS, 53 DNS"),
 "PROTOCOL":("Giao thức tầng 4",6,255,"6 TCP, 17 UDP, 1 ICMP"), "L7_PROTO":("Mã giao thức tầng 7",0.0,None,None),
 "IN_BYTES":("Byte vào",500,None,None), "OUT_BYTES":("Byte ra",1200,None,None), "IN_PKTS":("Gói tin vào",5,None,None),
 "OUT_PKTS":("Gói tin ra",8,None,None), "TCP_FLAGS":("Cờ TCP",24,255,None), "FLOW_DURATION_MILLISECONDS":("Thời lượng flow (ms)",1000,None,None)
}
GROUPS={"Kết nối":["L4_SRC_PORT","L4_DST_PORT","PROTOCOL","L7_PROTO"],"Lưu lượng":["IN_BYTES","OUT_BYTES","IN_PKTS","OUT_PKTS"],"Trạng thái và thời gian":["TCP_FLAGS","FLOW_DURATION_MILLISECONDS"]}
@st.cache_resource(show_spinner="Đang tải 6 mô hình và scaler...")
def get_models(): return load_all_predictors(ROOT)

st.markdown('<div class="hero"><h1>🛡️ Phát hiện tấn công mạng</h1><p>So sánh 6 chiến lược xử lý mất cân bằng · NF-UNSW-NB15</p></div>',unsafe_allow_html=True)
models, errors=get_models()
if errors:
 st.warning("Một số mô hình chưa tải được:")
 for n,e in errors.items():
  with st.expander(n): st.code(e)
if not models: st.error("Không tải được mô hình nào. Kiểm tra checkpoint/scaler."); st.stop()
selected=st.multiselect("Chọn mô hình dự đoán",list(models),default=list(models),help="Mỗi mô hình dùng scaler và threshold riêng đã chọn trên Validation.")
if not selected: st.info("Chọn ít nhất một mô hình."); st.stop()
with st.expander("Threshold đang sử dụng"):
 st.dataframe(pd.DataFrame([{"Mô hình":n,"Threshold (Validation)":models[n]["threshold"]} for n in selected]),hide_index=True,width="stretch")

manual,csvtab,info=st.tabs(["Một flow","Nhiều flow (CSV)","Thông tin"])
with manual:
 left,right=st.columns([3,2],gap="large")
 with left:
  with st.form("manual"):
   vals={}
   for group,features in GROUPS.items():
    st.markdown(f"**{group}**"); cols=st.columns(2)
    for i,f in enumerate(features):
     label,default,maximum,helptext=FIELDS[f]; typ=float if isinstance(default,float) else int
     vals[f]=cols[i%2].number_input(label,min_value=typ(0),max_value=None if maximum is None else typ(maximum),value=default,step=typ(1),format="%.3f" if typ is float else "%d",help=helptext or f)
   run=st.form_submit_button("Dự đoán bằng mô hình đã chọn",type="primary",width="stretch")
 if run:
  try:
   out,summary=predict_selected(models,pd.DataFrame([vals],columns=FEATURES),selected)
   st.session_state["manual_result"]=(out,summary,selected.copy())
  except Exception as exc: st.error(str(exc))
 with right:
  st.markdown("**Kết quả dự đoán**")
  saved=st.session_state.get("manual_result")
  if saved and saved[2]==selected:
   out,summary,_=saved
   for _,r in summary.iterrows():
    name=r["Mô hình"]; key=name.lower().replace(" ","_").replace("-","_").replace("=","")
    prob=float(out.iloc[0][f"{name} - P(Attack)"]); attack=int(out.iloc[0][f"{name} - Predict"]=="Attack")
    cls="attack" if attack else "benign"
    st.markdown(f'<div class="verdict {cls}"><b>{name}: {"⚠️ Attack" if attack else "✅ Benign"}</b><br>Xác suất Attack: {prob:.2%}<br>Threshold: {r["Threshold (Validation)"]:.6f}</div>',unsafe_allow_html=True)
   with st.expander("Bảng so sánh"): st.dataframe(summary,hide_index=True,width="stretch")
  else: st.info("Nhập 10 đặc trưng rồi bấm dự đoán.")

with csvtab:
 template=pd.DataFrame([{f:FIELDS[f][1] for f in FEATURES}])
 st.write("CSV cần đủ 10 cột đặc trưng. Cột bổ sung được giữ lại trong kết quả.")
 st.download_button("Tải CSV mẫu",template.to_csv(index=False).encode("utf-8-sig"),"network_flows_template.csv","text/csv")
 uploaded=st.file_uploader("Chọn file CSV",type=["csv"])
 if uploaded is not None:
  try:
   data=pd.read_csv(uploaded)
   if data.empty: st.warning("CSV không có dữ liệu.")
   elif len(data)>200000: st.error("Giới hạn 200.000 flow mỗi lần.")
   else:
    out,summary=predict_selected(models,data,selected)
    st.subheader("Tổng hợp theo mô hình")
    st.dataframe(summary,hide_index=True,width="stretch")
    st.caption("Mỗi mô hình chỉ có 2 cột: P(Attack) và Predict. Threshold riêng được giữ trong bảng tổng hợp phía trên. Hiển thị tối đa 1.000 dòng đầu; file tải xuống chứa toàn bộ kết quả.")
    st.dataframe(out.head(1000),hide_index=True,width="stretch")
    st.download_button("Tải toàn bộ kết quả CSV",out.to_csv(index=False).encode("utf-8-sig"),"nf_unsw_predictions_6models.csv","text/csv")
  except Exception as exc: st.error(f"Không xử lý được CSV: {exc}")
with info:
 st.markdown("""**Bài toán:** phân loại nhị phân Benign (0) / Attack (1).  
**Đầu vào:** 10 đặc trưng số của NF-UNSW-NB15.

- Baseline BCE
- Class Weight
- Under-sampling
- Over-sampling
- Focal Loss
- Cost-sensitive FN=10

Mỗi mô hình dùng scaler riêng, tạo xác suất bằng sigmoid và so sánh với threshold đã chọn trên Validation. Không tối ưu threshold bằng tập Test. Đây là demo offline, không bắt gói tin trực tiếp.""")
st.divider(); st.caption("Project 1 · Rare Network Attack Detection · HUST")
