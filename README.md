# MLOps eKYC

Phân loại ảnh giấy tờ mô phỏng MIDV-2020 thành `ID_Card` hoặc `Passport`.
Theo [quy trình nghiệm thu Bài tập 13](WORKFLOW.md) để gán nhãn, huấn luyện ứng viên, kiểm tra staging và vận hành vòng duyệt.

## Khởi động trên Windows, macOS và Linux

Từ thư mục gốc, với Docker Compose v2 đang chạy ở chế độ Linux containers:

```console
docker compose up --build -d --wait
```

Mở http://127.0.0.1:8081. Cùng lệnh này dựng image từ mã nguồn hiện tại và cập nhật container sau khi sửa mã hoặc tải phiên bản mới. Compose chờ ứng dụng qua healthcheck trước khi báo sẵn sàng. GitHub Actions tự dựng image và kiểm tra khởi động, trang Vận hành và API dự đoán trên mỗi push và pull request.

Webapp khởi động từ bản clone mới với Docker quản lý dữ liệu chạy trong volume `app-runs`. Nếu đã có kết quả trong thư mục `runs/` trên máy hoặc muốn thao tác trực tiếp với các file đầu ra, tạo thư mục đó rồi đặt `EKYC_RUNS_STORAGE=./runs` trong `.env` trước khi khởi động. Trên Linux, khi dùng thư mục trên máy, đặt `EKYC_CONTAINER_USER` theo UID:GID có quyền ghi vào thư mục. Image dùng `linux/amd64`, nên máy ARM cần bật giả lập amd64.

Để dùng bundle đã huấn luyện, đặt thư mục chứa `metadata.json` và `weights.pt` trong `./artifacts/models/`. Mở **Mô hình → Bundle trên máy**, chọn bundle rồi bấm **Kích hoạt bundle**. Trang này cũng tìm bundle trong `/app/runs` của app. Thư mục `./artifacts/models/` nằm trên máy và giữ bundle qua `docker compose down -v`.

Để tự nạp một bundle khi khởi động, đặt `EKYC_MODEL_BUNDLE=/app/models/<tên-thư-mục>` trong `.env`. Với endpoint từ xa, đặt `EKYC_SCORING_URL` và các biến xác thực. Có thể sao chép `.env.example` để bắt đầu. Xem [hướng dẫn Label Studio](labeling/README.md) để bật profile `review` và thiết lập dự án.

Nếu đã huấn luyện trên Azure ML, khởi động phiên bản có Azure CLI bằng một lệnh:

```console
docker compose -f compose.yaml -f compose.azure.yaml up --build --force-recreate -d --wait
```

Mở **Kết nối Azure**, đăng nhập Microsoft và chọn **Resource Group** và
**Workspace**. Để dùng mô hình đã huấn luyện, chọn hoặc nhập tên job đã
hoàn tất có output `model_bundle`, rồi bấm **Nạp mô hình từ job**.
Để chạy một lượt mới, bấm **Bắt đầu huấn luyện**.
Ứng dụng tìm compute và cặp dataset/manifest có phiên bản từ job eKYC đã
hoàn tất gần nhất trong workspace. Job cũ cung cấp thông tin cấu hình cho
job mới. Nếu chưa có job tương thích, ứng dụng tìm các asset
`ekyc-midv-frames` và `ekyc-midv-manifest` có cùng phiên bản. Workspace cần
có Azure ML Compute cluster sẵn sàng và bộ dữ liệu đã đăng ký.

Tài khoản người dùng cần có quyền gửi job và đọc output trong workspace đã
chọn. Có thể chọn **Đăng xuất Azure** để xóa phiên CLI của màn hình này.
Cấu hình cụ thể cũng có thể được cấp qua `.env` bằng `AZ_SUBSCRIPTION`,
`AZ_RESOURCE_GROUP`, `AZ_WORKSPACE`, `EKYC_AZURE_COMPUTE`,
`EKYC_AZURE_MANIFEST` và `EKYC_AZURE_DATASET` hoặc `EKYC_AZURE_ARCHIVE`.

Job huấn luyện mới được gửi khi có yêu cầu từ giao diện. Khi job hoàn tất và xuất bundle, webapp tự nạp mô hình của lần chạy đó. Xem mã job và tiến độ trong **Kết nối Azure**. Có thể đặt `EKYC_AZURE_RESUME_JOB` cùng cấu hình Azure để tiếp tục theo dõi một job cụ thể khi khởi động. Phiên Azure CLI và cấu hình được lưu qua restart bằng Docker volumes. Ứng dụng yêu cầu đăng nhập lại khi phiên Azure hết hạn hoặc volume bị xóa.

Job đang chạy tiếp tục trên Azure khi container khởi động lại giữa chừng. Nếu chưa có workspace, có thể dùng **Tạo workspace mới** để tạo tài nguyên sau khi xác nhận.

Để dọn môi trường Azure cũ, mở **Kiểm tra và xóa Resource Group** trong
**Kết nối Azure**, xem danh sách tài nguyên và nhập lại tên nhóm. Ứng dụng
xóa vĩnh viễn các workspace trong nhóm rồi xóa nhóm cùng tài nguyên còn lại.
Các tài nguyên ở Resource Group khác vẫn thuộc phạm vi quản lý riêng.
Sau khi Azure xác nhận xóa xong, dùng **Tạo workspace mới** với một
Resource Group chưa tồn tại.

Khi phát triển, chạy `docker compose up --build --watch` để Compose tự dựng lại image và thay container khi lưu thay đổi mã nguồn, Dockerfile hoặc danh sách phụ thuộc. Giữ terminal này mở và tải lại trang để xem giao diện mới. Vì chế độ watch có thể thay container ngay khi lưu file, hãy dừng watch trước khi chạy một lượt huấn luyện cần giữ đến khi hoàn tất. Nếu muốn dùng mã từ máy qua bind mount, vẫn có thể dùng `-f compose.yaml -f compose.dev.yaml`.

Các bước chạy Python trực tiếp bên dưới dùng Linux và Python 3.11.

| Thư mục | Trách nhiệm |
|---|---|
| `data_pipeline/` | Kiểm tra ảnh, lấy mẫu và tạo manifest theo tập chia. |
| `labeling/` | Cấu hình Label Studio, nhập nhãn và xuất bản manifest đã duyệt. |
| `modeling/` | Huấn luyện, đánh giá, đóng gói và phục vụ dự đoán. |
| `demo/` | Giao diện thử dự đoán và hàng đợi duyệt. |
| `demo/azure/` | Phiên Azure CLI, tra cứu tài nguyên, gửi job và nạp bundle cho webapp. |
| `azure/` | Cấu hình chạy trên Azure ML và các phép đo vận hành. |
Dữ liệu và kết quả huấn luyện có thể lưu ngoài repo.

```bash
python3.11 -m venv .venv/release
source .venv/release/bin/activate
python -m pip install -r requirements.txt
```

## 1. Chuẩn bị dữ liệu

Đặt `source_dir` theo vị trí đã giải nén. Chọn `run` mới cho mỗi lần chạy.

```bash
source_dir=/path/to/MIDV2020_sample_5GB
run="$HOME/.local/share/mlops-ekyc/runs/midv-5gb"
python -m data_pipeline.prepared_midv --source "$source_dir" --output "$run/inputs"
```

Pipeline đọc tại chỗ năm thư mục `clips`, `photo`, `scan_rotated`,
`scan_upright`, `templates`. Mỗi giấy tờ có ba frame video cách nhau ít nhất
10 frame và một ảnh từ mỗi nguồn tĩnh. Split theo template cố định, loại
`rus_internalpassport` và kiểm tra JPEG trùng byte, ảnh lỗi và các nguồn
thiếu giấy tờ. File `provenance.json` ghi kích thước và SHA-256 của các
manifest. Nhãn chất lượng để trống trước khi duyệt.

`train.csv`, `validation.csv` và `test.csv` dùng cho huấn luyện, chọn
checkpoint và đánh giá cuối tương ứng. Với chín template hiện có, chia
5/2/2 template để cả ba tập đều có thẻ định danh và hộ chiếu.
`development.csv` gộp train và validation cho pipeline huấn luyện,
còn `held-out.csv` có cùng nội dung với `test.csv`.

Với đầu vào `clips.tar`, tạo một bộ nhỏ để chạy thử.

```bash
python -m data_pipeline.midv2020 --source /path/to/clips.tar \
  --output "$run/clips" --max-clips-per-template 2
python -m modeling.train --dataset-root "$run/clips" \
  --manifest "$run/clips/manifest.csv" --output-dir "$run/clips-model" --device cpu
```

Bundle của bộ chạy thử nằm ở `"$run/clips-model"` và dùng được ở bước 3.

## 2. Huấn luyện và đánh giá

Với bộ đã giải nén từ bước 1, so sánh hai cấu hình trên validation, khóa
lựa chọn rồi đánh giá test. Lần đầu cần tải trọng số ImageNet.

```bash
holdout_hash=$(sha256sum "$run/inputs/held-out.csv" | cut -d ' ' -f 1)
python -m modeling.quality_compare compare --dataset-root "$source_dir" \
  --development "$run/inputs/development.csv" --held-out-sha256 "$holdout_hash" \
  --output "$run/comparison-cpu" --device cpu --workers 0 --epochs 3
python -m modeling.quality_compare seal --comparison "$run/comparison-cpu" \
  --output "$run/selected"
python -m modeling.quality_compare evaluate --dataset-root "$source_dir" \
  --base-manifest "$run/inputs/manifest.csv" --held-out "$run/inputs/held-out.csv" \
  --output "$run/selected" --device cpu --workers 0
```

Bundle nằm ở `"$run/selected/bundle"`. Kết quả đánh giá lưu accuracy,
macro-F1, recall, confusion matrix và số mẫu. Huấn luyện chất lượng ảnh
cần [nhãn Label Studio](labeling/README.md).

## 3. Chạy API và demo

```bash
azmlinfsrv --entry_script modeling/score.py \
  --model_dir "$(realpath "$run/selected/bundle")" --port 5002
```

Trong terminal thứ hai, ở thư mục gốc của repo, đặt `run` như ở bước 1 và chạy các lệnh sau.

```bash
source .venv/release/bin/activate
export EKYC_SCORING_URL=http://127.0.0.1:5002/score
threshold=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["confidence_threshold"])' \
  "$run/selected/bundle/metadata.json")
python -m demo.server --monitoring-threshold "$threshold" \
  --monitoring-db "$run/monitoring.sqlite3"
```

Mở [demo](http://127.0.0.1:8081) và gửi JPEG hoặc PNG mô phỏng tối đa 8 MiB.
Chọn [Vận hành](http://127.0.0.1:8081/monitoring) trong menu để xem 20
lượt dự đoán gần nhất và các chỉ số trong 15 phút, 1 giờ hoặc 24 giờ.
Demo đẩy sự kiện mới qua SSE và lưu lịch sử dự đoán trong SQLite.
Khi đã cấu hình lô duyệt, mở **Gán nhãn → Duyệt lại ảnh** để ghi nhãn
qua Label Studio. Xem [cấu hình lô duyệt và tài khoản](labeling/README.md#duyệt-trong-webapp).

Để xem job Azure ML và log, đăng nhập Azure CLI có extension `ml`, cấp quyền
đọc workspace rồi export `AZ_SUBSCRIPTION`, `AZ_RESOURCE_GROUP` và `AZ_WORKSPACE`
trước khi chạy demo. Có thể trỏ `EKYC_AZ_CLI` tới CLI trong môi trường riêng.
Danh sách hiển thị tối đa 50 job gần đây, kể cả job đã lưu trữ. Nút **Xem log**
mở luồng log tối đa 2 phút hoặc 256 KiB cho mỗi lần xem.

Danh sách Azure tự làm mới mỗi 30 giây. Khi chạy bằng Docker, cấu hình bổ sung dựng image có Azure CLI. Luồng vận hành qua CLI dùng volume `azure-config` mặc định. Đặt `EKYC_AZURE_CONFIG_DIR` nếu cần gắn thư mục đăng nhập trên máy.

```console
docker compose -f compose.yaml -f compose.azure.yaml up --build -d --wait
```

Nếu phiên đăng nhập hết hạn, chạy `docker compose -f compose.yaml -f compose.azure.yaml exec app az login --use-device-code`.

Xem [hàng đợi duyệt và huấn luyện lại](labeling/README.md) hoặc
[triển khai Azure ML](azure/README.md).

## Kiểm tra mã nguồn

```bash
python -m compileall -q azure data_pipeline demo labeling modeling
```

Các bộ kiểm thử riêng được lưu và chạy cục bộ.
