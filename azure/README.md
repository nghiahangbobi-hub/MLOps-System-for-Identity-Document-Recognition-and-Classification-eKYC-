# Triển khai trên Azure ML

## Bản đầy đủ trên Azure

Bản đầy đủ chạy web quản trị và Label Studio trên VM `vm-ekyc-full-demo`.
URL `ekyc-web-demo` trên Container Apps hiện chuyển tiếp tới VM và yêu cầu
đăng nhập qua HTTPS. Xem [cấu hình, quyền truy cập và cách dừng VM](full/README.md).
Các trang mô hình, gán nhãn, giám sát và kết nối Azure được giữ trong bản này.

Để cập nhật bản đầy đủ, dùng `azure/full/update.ps1` với SSH config riêng.
Script `azure/update-web.ps1 -PredictionOnly` chỉ dành cho việc chủ động quay
lại bản dự đoán rút gọn mô tả bên dưới.

## Bản chỉ dự đoán trên Azure Container Apps (phương án cũ)

Web dự đoán dùng `azure/Dockerfile.web` và entry point `webapp.public`.
Giao diện gọi Azure ML từ máy chủ; đặt `EKYC_SCORING_URL`,
`EKYC_SCORING_KEY` và `EKYC_SCORING_DEPLOYMENT=quality-staging`.
Khóa được cấu hình bằng Container Apps secret. Entry point công khai chỉ
phục vụ trang dự đoán, hai asset giao diện, `/api/model`, `/healthz` và
`POST /predict`; các route quản trị trả 404.

Bản công khai chưa lưu ảnh thành tác vụ Label Studio và không có nút
**Gửi duyệt**. Cờ `needs_review` chỉ biểu thị kết quả cần người xác nhận.
Để dùng luồng duyệt trên máy local, chạy app cùng Label Studio bằng Compose,
đặt `EKYC_REVIEW_INTAKE=1` trong `.env`; nút xuất hiện khi dự đoán cần duyệt.
Ảnh đã thử trên web Azure cần được đưa lại từ ảnh gốc vào app local.
Luồng này chưa được kiểm chứng bằng một vòng gán nhãn và retrain mới trong
lần kiểm thử demo ngày 05/12/2026.

Triển khai demo hiện có trong `rg-ekyc-demo`: ứng dụng `ekyc-web-demo`,
môi trường `cae-ekyc-web-demo`, danh tính `id-ekyc-web-demo` được cấp
`AcrPull` trên registry hiện có. Cấu hình scale là 0–1 replica,
0,25 vCPU và 0,5 GiB RAM. Các VM của Azure ML endpoint vẫn được tính
phí độc lập với việc web giảm về 0 replica.

Để cập nhật web bằng mã hiện tại, đăng nhập Azure CLI đúng subscription,
mở Docker Desktop rồi chạy từ PowerShell:

```powershell
.\azure\update-web.ps1 -PredictionOnly
```

Script build/push image và cập nhật ứng dụng đã có, giữ cấu hình secret và
endpoint. Hướng dẫn bên dưới dành cho dữ liệu, huấn luyện và Azure ML endpoint.

Chạy từ thư mục gốc bằng Bash, trong môi trường Python ở [README](../README.md).
Cần Azure CLI, workspace Azure ML sẵn có và quyền đọc/ghi Blob cho người tải
lên. Danh tính chạy job cần quyền đọc dữ liệu. Các lệnh minh họa dùng
datastore `workspaceblobstore` và ảnh giấy tờ mô phỏng.

## 1. Đăng ký dữ liệu

Dùng manifest đã duyệt theo [quy trình Bài tập 13](../WORKFLOW.md).
Chọn thư mục ảnh gốc và phiên bản Blob mới. Với các vòng HITL dùng cùng bộ ảnh,
có thể dùng lại asset ảnh và đăng ký manifest mới.

```bash
az login --use-device-code
az account list -o table
export AZ_SUBSCRIPTION='<subscription ID>'
export AZ_RESOURCE_GROUP='<resource group>'
export AZ_WORKSPACE='<workspace>'
az account set --subscription "$AZ_SUBSCRIPTION"
az extension add --name ml

export BLOB_ACCOUNT='<storage account backing workspaceblobstore>'
export BLOB_CONTAINER='<container backing workspaceblobstore>'
export DATASET_ROOT="Data/MIDV2020_sample_5GB"
export REVIEWED_MANIFEST="runs/assignment13/labeling/reviewed-v1.csv"
export DATA_VERSION="$(date -u +%Y%m%d%H%M%S)"
export BLOB_PREFIX="ekyc/midv/$DATA_VERSION"
local_run=$(mktemp -d)
az storage blob list --auth-mode login --account-name "$BLOB_ACCOUNT" \
  --container-name "$BLOB_CONTAINER" --num-results 1 -o none
python -m data_pipeline.stage --dataset-root "$DATASET_ROOT" \
  --manifest "$REVIEWED_MANIFEST" --output "$local_run/dataset"

az storage blob upload-batch --auth-mode login --account-name "$BLOB_ACCOUNT" \
  --destination "$BLOB_CONTAINER" --destination-path "$BLOB_PREFIX" \
  --source "$local_run/dataset"
az storage blob list --auth-mode login --account-name "$BLOB_ACCOUNT" \
  --container-name "$BLOB_CONTAINER" --prefix "$BLOB_PREFIX/" \
  --query '[].name' -o tsv
```

```bash
workspace=(--subscription "$AZ_SUBSCRIPTION" --resource-group "$AZ_RESOURCE_GROUP" --workspace-name "$AZ_WORKSPACE")
data_uri="azureml://datastores/workspaceblobstore/paths/$BLOB_PREFIX"
az ml data create "${workspace[@]}" --name ekyc-midv-frames --version "$DATA_VERSION" \
  --type uri_folder --path "$data_uri/"
az ml data create "${workspace[@]}" --name ekyc-midv-manifest --version "$DATA_VERSION" \
  --type uri_file --path "$data_uri/manifest.csv"
az ml data show "${workspace[@]}" --name ekyc-midv-frames --version "$DATA_VERSION" -o table
az ml data show "${workspace[@]}" --name ekyc-midv-manifest --version "$DATA_VERSION" -o table
export AZ_DATASET_ASSET="azureml:ekyc-midv-frames:$DATA_VERSION"
export AZ_MANIFEST_ASSET="azureml:ekyc-midv-manifest:$DATA_VERSION"
```

## 2. Gửi job huấn luyện

Sau khi đăng ký manifest đã duyệt, có thể gửi job từ **Vận hành → Azure ML Jobs**.
Trong `.env`, đặt `EKYC_AZURE_COMPUTE` bằng tên compute,
`EKYC_AZURE_DATASET` bằng asset ảnh và `EKYC_AZURE_MANIFEST` bằng asset
manifest. Hai asset cần có phiên bản cụ thể, ví dụ `azureml:ekyc-midv-manifest:20261125`.
Khởi động lại cấu hình Compose Azure, kiểm tra tên manifest rồi bấm
**Phê duyệt và gửi job Azure**. Webapp gửi 3 epoch và hiển thị job ID.
Gửi lại cùng hai asset, compute và mã huấn luyện sẽ trả về job đã có.
Sau khi sửa mã huấn luyện, có thể gửi lượt mới với cùng phiên bản dữ liệu.

Các lệnh bên dưới hướng dẫn chuẩn bị compute, môi trường và gửi job từ CLI.

Dùng compute sẵn có hoặc tạo compute theo quota vùng của workspace.
Ví dụ sau dùng Japan East. Chờ compute ở trạng thái `Succeeded`.

```bash
workspace=(--subscription "$AZ_SUBSCRIPTION" --resource-group "$AZ_RESOURCE_GROUP" --workspace-name "$AZ_WORKSPACE")
az ml compute list-usage "${workspace[@]}" --location japaneast -o table
export AZ_COMPUTE=ekyc-cpu
az ml compute create "${workspace[@]}" --name "$AZ_COMPUTE" --type amlcompute \
  --size Standard_D2s_v3 --min-instances 0 --max-instances 1 \
  --idle-time-before-scale-down 120
az ml compute show "${workspace[@]}" --name "$AZ_COMPUTE" --query provisioning_state -o tsv
```

```bash
work_dir=$(mktemp -d)
python azure/stage.py "$work_dir/aml"
spec="$work_dir/aml"
workspace=(--subscription "$AZ_SUBSCRIPTION" --resource-group "$AZ_RESOURCE_GROUP" --workspace-name "$AZ_WORKSPACE")
az ml environment create "${workspace[@]}" -f "$spec/environment-training.yml"
job=$(az ml job create "${workspace[@]}" -f "$spec/train.yml" \
  --set "compute=azureml:$AZ_COMPUTE" "inputs.dataset.path=$AZ_DATASET_ASSET" \
        "inputs.manifest.path=$AZ_MANIFEST_ASSET" --query name -o tsv)
az ml job stream "${workspace[@]}" --name "$job"
az ml job show "${workspace[@]}" --name "$job" --query status -o tsv
```

Sau một vòng duyệt, đăng ký manifest mới thành data asset `uri_file` với
phiên bản mới, cập nhật `AZ_MANIFEST_ASSET` rồi gửi job thủ công. Dùng lại
asset thư mục ảnh gốc. Job dùng MobileNetV3 pretrained, chọn trên validation
và đánh giá test sau khi khóa checkpoint. Kết quả gồm output `evidence` và
`model_bundle` cho ứng viên qua kiểm tra offline.

### Huấn luyện từ file TAR MIDV-2020

Dùng `train-full-midv.yml` với asset `uri_file` chứa file TAR và asset
`uri_file` chứa manifest đã duyệt. Manifest cần có SHA-256 ảnh gốc.
Chạy `python azure/stage.py "$spec" --training-only` để chuẩn bị mã. Đặt
`AZ_ARCHIVE_ASSET` và `AZ_MANIFEST_ASSET` thành ID phiên bản của hai asset.

```bash
az ml job create "${workspace[@]}" -f "$spec/train-full-midv.yml" \
  --set "compute=azureml:$AZ_COMPUTE" "inputs.archive.path=$AZ_ARCHIVE_ASSET" \
        "inputs.reviewed.path=$AZ_MANIFEST_ASSET"
```

Job dùng ảnh trong TAR để phân loại loại giấy tờ và tính loss chất lượng
trên các ảnh có nhãn đã duyệt. Xem `archive-summary.json` trong output
`evidence` để kiểm tra số ảnh, phần chia tập và số nhãn chất lượng.

## 3. Triển khai và kiểm tra

Với Docker Compose Azure, đặt `EKYC_AZURE_AUTO_DEPLOY=1`, `AZ_ENDPOINT` và
`EKYC_AZURE_ENDPOINT_SKU` trong `.env` trước khi khởi động webapp. Khi job mà
webapp đang theo dõi hoàn tất, ứng viên qua kiểm tra phát hành sẽ được cập
nhật vào deployment `blue` trên cùng URL. Webapp gọi thử endpoint sau cập
nhật và khôi phục phiên bản trước nếu kiểm tra thất bại. Deployment dùng
một VM tính phí và có thể gián đoạn khi cập nhật.

Với job đã hoàn tất và workspace đã chọn trên webapp, có thể phát hành thủ công.

```bash
docker compose -f compose.yaml -f compose.azure.yaml exec -T app \
  python -m webapp.azure.endpoint --job "$job" --endpoint "$AZ_ENDPOINT" \
  --instance-type "$AZ_INSTANCE_TYPE"
```

Để webapp gọi endpoint ngay khi khởi động, đặt `EKYC_SCORING_URL` và
`EKYC_SCORING_KEY`. Để trống `EKYC_SCORING_DEPLOYMENT` để đi theo lưu lượng
của endpoint khi đổi slot.

Để kiểm thử một ứng viên chưa đạt cổng phát hành, dùng
`quality-staging.yml` với model đã đăng ký và endpoint thử nghiệm có sẵn.
Deployment này giữ 0% traffic và bật `EKYC_FORCE_REVIEW=1`. Gọi đích danh
`quality-staging` qua header `azureml-model-deployment` hoặc tham số
`--deployment-name` của Azure CLI. Tiêu chí phát hành được kiểm tra riêng
bằng `modeling.workflow check-release`. Đặt tên endpoint trong
[truy vấn low confidence](telemetry-quality-staging.kql) trước khi chạy.

Sau khi job `Completed`, tải output `evidence`, tìm thư mục chứa
`workflow.json` và kiểm tra hash cùng kết luận của ứng viên. [Lệnh tải output của Azure CLI](https://learn.microsoft.com/cli/azure/ml/job#az-ml-job-download)

```bash
az ml job download "${workspace[@]}" --name "$job" --output-name evidence \
  --download-path "$work_dir/evaluation"
evidence=$(python -c 'from pathlib import Path; import sys; print(next(Path(sys.argv[1]).rglob("workflow.json")).parent)' "$work_dir/evaluation")
python -m modeling.workflow check-release --run "$evidence"
```

Khi kiểm tra qua, đặt `AZ_MODEL_VERSION` thành phiên bản chưa dùng,
`AZ_ENDPOINT` thành tên endpoint và `AZ_INSTANCE_TYPE` thành SKU có quota.
Tạo deployment staging ở 0% lưu lượng. Nếu muốn dùng ứng viên huấn luyện cục bộ,
chạy cùng lệnh `check-release` và đăng ký thư mục bundle đã kiểm tra.

```bash
az ml environment create "${workspace[@]}" -f "$spec/environment-inference.yml"
az ml model create "${workspace[@]}" --name ekyc-document-classifier \
  --version "$AZ_MODEL_VERSION" --type custom_model \
  --path "azureml://jobs/$job/outputs/model_bundle"
az ml online-endpoint create "${workspace[@]}" -f "$spec/endpoint.yml" --name "$AZ_ENDPOINT"
az ml online-deployment create "${workspace[@]}" -f "$spec/deployment.yml" \
  --endpoint-name "$AZ_ENDPOINT" \
  --set "model=azureml:ekyc-document-classifier:$AZ_MODEL_VERSION" "instance_type=$AZ_INSTANCE_TYPE"
az ml online-deployment show "${workspace[@]}" --endpoint-name "$AZ_ENDPOINT" \
  --name blue --query provisioning_state -o tsv
```

```bash
export EKYC_SCORING_URL=$(az ml online-endpoint show "${workspace[@]}" \
  --name "$AZ_ENDPOINT" --query scoring_uri -o tsv)
export EKYC_SCORING_KEY=$(az ml online-endpoint get-credentials "${workspace[@]}" \
  --name "$AZ_ENDPOINT" --query primaryKey -o tsv)
export EKYC_SCORING_DEPLOYMENT=blue
python -m webapp.server --port 8081
```

Trong menu webapp, chọn **Vận hành** để xem số liệu. Để bật số liệu Azure,
cấu hình diagnostic logs theo phần Monitoring bên dưới. Sau đó đặt
`EKYC_LOG_ANALYTICS_WORKSPACE` thành **Workspace ID** (GUID), export `AZ_ENDPOINT`
và `EKYC_SCORING_DEPLOYMENT` (mặc định `blue`) trước khi chạy webapp.
Nút **Tải tỷ lệ độ tin cậy thấp** dùng Azure CLI đã đăng nhập và có quyền đọc workspace.

Mở http://127.0.0.1:8081, gửi ảnh và kiểm tra dự đoán cùng trạng thái HTTP. Đặt `MOCK_IMAGE` là đường dẫn ảnh, `CLIENT_LOCATION` là vị trí thực của máy đo. Đo riêng với lưu lượng trình duyệt và lưu JSON kết quả.

```bash
python -m azure.benchmark --runs 100 --client-location "$CLIENT_LOCATION" \
  --target-location japaneast scoring "$MOCK_IMAGE" --warmup 3 > staging-benchmark.json
```

Xem dự đoán mẫu và `staging-benchmark.json` trước khi chuyển lưu lượng.
Benchmark trả mã lỗi nếu bất kỳ lượt đo nào thất bại hoặc vượt 3 giây.
Khởi động lại webapp để nạp cấu hình mới.

```bash
az ml online-endpoint update "${workspace[@]}" --name "$AZ_ENDPOINT" --traffic "blue=100"
unset EKYC_SCORING_DEPLOYMENT
```

Bật diagnostic settings cho console và traffic log khi cần theo dõi bằng
[telemetry.kql](telemetry.kql) và [telemetry-low-confidence.kql](telemetry-low-confidence.kql).
Dọn endpoint thử nghiệm sau khi sử dụng.

```bash
az ml online-endpoint delete "${workspace[@]}" --name "$AZ_ENDPOINT" --yes
unset EKYC_SCORING_URL EKYC_SCORING_KEY EKYC_SCORING_DEPLOYMENT
```
