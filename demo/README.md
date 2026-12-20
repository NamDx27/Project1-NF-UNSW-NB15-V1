# Streamlit Demo - So sánh 6 mô hình NF-UNSW-NB15

Demo cho phép nhập thủ công một flow hoặc tải CSV, chọn một hay nhiều mô hình, so sánh xác suất/nhãn dự đoán và tải CSV kết quả. Mỗi mô hình dùng scaler và threshold riêng.

## Chạy (PowerShell tại thư mục gốc project)
```powershell
py -3 -m pip install -r demo/requirements-demo.txt
py -3 -m streamlit run demo/app.py
```

## Threshold chọn trên Validation
| Mô hình | Threshold |
|---|---:|
| Baseline BCE | 0.102537 |
| Class Weight | 0.650487 |
| Under-sampling | 0.542211 |
| Over-sampling | 0.706434 |
| Focal Loss | 0.493586 |
| Cost-sensitive FN=10 | 0.493404 |

CSV cần đủ 10 cột: `L4_SRC_PORT`, `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO`, `IN_BYTES`, `OUT_BYTES`, `IN_PKTS`, `OUT_PKTS`, `TCP_FLAGS`, `FLOW_DURATION_MILLISECONDS`. Không đưa `Label` hoặc `Attack` vào làm đầu vào. Giới hạn 200.000 flow/lần. Đây là demo offline, không giám sát mạng trực tiếp.
