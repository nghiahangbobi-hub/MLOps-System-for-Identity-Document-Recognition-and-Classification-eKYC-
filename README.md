# MLOps eKYC

Webapp phân loại ảnh giấy tờ mô phỏng MIDV-2020 thành `ID_Card` hoặc `Passport`, gán nhãn qua Label Studio và huấn luyện trên Azure ML.

## Khởi động

Chạy từ thư mục gốc với Docker ở chế độ Linux containers.

```console
docker compose up --build -d --wait
```

- [Webapp eKYC](http://127.0.0.1:8081)
- [Label Studio](http://127.0.0.1:8080)

Đặt bundle chứa `metadata.json` và `weights.pt` trong `artifacts/models/`, rồi chọn **Mô hình → Bundle trên máy**. Dùng [`.env.example`](.env.example) để cấu hình cổng, dataset, bundle tự nạp hoặc endpoint suy luận.

Để dùng Azure CLI và quản lý job từ mục **Kết nối Azure**, chạy:

```console
docker compose -f compose.yaml -f compose.azure.yaml up --build -d --wait
```

Dữ liệu chạy và nhãn được lưu trong Docker volumes. Tạo `runs/` và đặt `EKYC_RUNS_STORAGE=./runs` để truy cập kết quả từ máy. Khi phát triển, dùng `docker compose up --build --watch`.

## Cấu trúc

- `webapp/` chạy một tiến trình HTTP, với bốn mô-đun `prediction/`, `labeling/`, `operations/` và `azure/`. Giao diện dùng chung nằm trong `webapp/assets/`.
- `data_pipeline/`, `labeling/` và `modeling/` chứa các lệnh xử lý dữ liệu, nhập nhãn và huấn luyện. `azure/` chứa cấu hình triển khai và benchmark.
- `tests/` chứa các bài kiểm tra dự đoán và gán nhãn mà CI chạy với Docker Compose.

## Chạy suy luận cục bộ

Trên Linux, dùng Python 3.11 với các gói trong `requirements.txt` rồi chạy scoring server với đường dẫn tới bundle.

```console
azmlinfsrv --entry_script modeling/score.py --model_dir /path/to/bundle --port 5002
```

Mở webapp trực tiếp bằng `python -m webapp.server`. Đặt `EKYC_SCORING_URL=http://127.0.0.1:5002/score` trước khi chạy để dùng scoring server.

Xem [quy trình dữ liệu và mô hình](WORKFLOW.md), [hướng dẫn gán nhãn](labeling/README.md) và [triển khai Azure ML](azure/README.md).
