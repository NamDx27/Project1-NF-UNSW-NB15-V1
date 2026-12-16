# Streamlit Demo - NF-UNSW-NB15

## Chức năng
- Nhập thủ công 10 đặc trưng của một network flow.
- Tải CSV để dự đoán hàng loạt.
- Hiển thị nhãn Benign/Attack và xác suất dự đoán Attack.
- Tải CSV kết quả.

Demo chỉ nạp model Over-sampling đã huấn luyện; không huấn luyện lại.

## Cấu trúc cần có
Giải nén thư mục `demo/` vào thư mục gốc project, ngang cấp với `project_config.py`. Để Streamlit dùng giao diện sáng, chép thư mục `demo/.streamlit/` thành `.streamlit/` ở thư mục gốc project (nếu chưa có cấu hình Streamlit khác).

```text
Project1/
|-- project_config.py
|-- results/
|   `-- resampling/
|       |-- oversampling_pytorch_model.pth
|       `-- scaler_info.pth
`-- demo/
    |-- app.py
    |-- predictor.py
    |-- README.md
    `-- requirements-demo.txt
```

Ứng dụng cũng dò tìm thư mục kết quả cũ `results/resampling_pytorch_results/`.

## Cài đặt (PowerShell, tại thư mục gốc project)
```powershell
py -3 -m pip install -r demo/requirements-demo.txt
```

## Chạy
```powershell
py -3 -m streamlit run demo/app.py
```

## CSV đầu vào
Cần đủ 10 cột:
`L4_SRC_PORT`, `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO`, `IN_BYTES`,
`OUT_BYTES`, `IN_PKTS`, `OUT_PKTS`, `TCP_FLAGS`,
`FLOW_DURATION_MILLISECONDS`.

Có thể có cột bổ sung; ứng dụng chỉ dùng 10 đặc trưng trên.

## Threshold
Threshold cố định `0.706434`, được chọn trên Validation. Demo không tự tối ưu threshold.

## Lưu ý
- Không đưa `Label` hoặc `Attack` vào đầu vào dự đoán.
- Không cần dataset huấn luyện hoặc split file để chạy demo; chỉ cần checkpoint và scaler.
- Đây là demo dự đoán offline, không phải hệ thống giám sát mạng trực tiếp.
- Xác suất đầu ra không mặc nhiên là xác suất rủi ro đã hiệu chuẩn.
