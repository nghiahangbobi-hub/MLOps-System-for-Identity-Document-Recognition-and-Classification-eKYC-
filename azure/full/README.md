# Web eKYC đầy đủ trên Azure VM

Chạy cùng web quản trị, Label Studio và Caddy trên một VM Ubuntu 24.04,
SKU `Standard_B2ls_v2` (2 vCPU, 4 GiB), ổ OS Standard SSD 64 GiB.
SQLite, ảnh, model và trạng thái Azure nằm trong `/srv/ekyc/data` trên ổ VM.
Không đặt SQLite trên SMB và không dùng filesystem tạm của Container Apps.

## Phạm vi và bảo vệ truy cập

- Web chạy `webapp.server`, có đầy đủ trang dự đoán, mô hình, gán nhãn,
  giám sát và kết nối Azure. `EKYC_PUBLIC_DEMO=1` mở các trang, dự đoán và
  Gửi duyệt trực tiếp qua HTTPS, không hỏi đăng nhập web.
- Label Studio ở cùng hostname, cổng HTTPS 8443, chỉ dùng tài khoản Label Studio
  riêng; không có hộp thoại Basic tại gateway. Cổng 8080/8081 không mở ra Internet.
  `CSRF_TRUSTED_ORIGINS` chỉ cho origin HTTPS cổng 8443 của Label Studio,
  để form đăng nhập hoạt động sau reverse proxy mà vẫn giữ kiểm tra CSRF.
- Các API thay đổi nhãn, mô hình, cấu hình và tạo job vẫn yêu cầu thông tin
  quản trị trong Authorization; khách nhận 403, không bị bật hộp thoại đăng nhập.
- NSG cho phép 80 (cấp/gia hạn chứng chỉ), 443 và 8443. SSH chỉ cho IP quản trị.
- Managed Identity riêng có Reader trên resource group, Contributor trên
  workspace ML, Storage Blob Data Contributor trên storage chứa dữ liệu,
  và AcrPull trên registry. Không cấp Contributor toàn subscription.
- Web cũ trên Container Apps có thể dùng `Dockerfile.proxy` để chuyển tiếp
  tới VM và giữ URL. `EKYC_ADDITIONAL_PUBLIC_ORIGINS` chỉ chứa origin này.

## Huấn luyện lại có phê duyệt

`EKYC_REVIEW_INTAKE=1` bật Gửi duyệt. `EKYC_REVIEW_AUTO_TRAIN=0` tiếp tục
chuyển ảnh sang Label Studio nhưng không gửi job khi chỉ có annotation mới.
Người vận hành vào Gán nhãn, cập nhật nhãn và bấm
**Phê duyệt nhãn và huấn luyện lại**. API kiểm tra phiên Azure, cấu hình folder
và nhãn hợp lệ. `EKYC_AZURE_AUTO_DEPLOY=0` giữ phát hành endpoint là bước riêng;
`EKYC_AZURE_AUTO_ACTIVATE=0` lưu và kiểm tra bundle trong tiến trình riêng,
giữ mô hình phục vụ hiện có. Người vận hành xem kết quả đánh giá trước khi
chọn mô hình tại trang Mô hình; job Completed không có nghĩa là mô hình tốt hơn.

Ảnh trùng SHA-256 với train được cập nhật nhãn tại dòng hiện có, không thêm
bản sao. Ảnh validation/test bị chặn khỏi luồng retrain. Nếu nhãn train không
đổi, thao tác phê duyệt thủ công có thể huấn luyện lại manifest hiện có; nó
không làm tăng số ảnh hoặc số nhãn. Chế độ tự đồng bộ không chạy lại khi
không có thay đổi. Hồ sơ phê duyệt được lưu trong `runs/review-intake/approvals`.

## Các tệp triển khai

Đặt `compose.yaml`, `Caddyfile`, `bootstrap.sh`, `seed.py` tại `/srv/ekyc`.
Các tệp cấu hình riêng được tạo ngoài repository:

- `private.env`: image, hostname, client ID của Managed Identity; dùng với
  `docker compose --env-file private.env`.
- `app.env`: tài khoản truy cập web, tài khoản API Label Studio, URL endpoint,
  tham chiếu dataset/manifest và cấu hình Managed Identity. Khóa endpoint được
  đọc bằng Managed Identity lúc khởi động và chỉ giữ trong bộ nhớ tiến trình.
- `studio.env`: tài khoản khởi tạo Label Studio.
- `gateway.env`: hostname, username web và hash mật khẩu cho gateway.

Giữ các tệp riêng ở quyền 600; không commit lên Git. Bản seed sử dụng manifest
reviewed390 có sẵn và tải 1.827 ảnh từ Blob trong Azure, kiểm tra SHA-256 từng ảnh.
Không tạo annotation hoặc nhãn người duyệt giả để làm minh chứng.
Lưu các tệp env bằng xuống dòng LF; `bootstrap.sh` đọc `private.env` bằng Bash.

Managed Identity chỉ có quyền trong resource group/workspace hiện có. Các
thao tác tạo hoặc xóa resource group khác qua trang Kết nối Azure không
được cấp quyền trong cấu hình cloud này.

## Cập nhật mã nguồn

Từ thư mục repository, chạy `azure/full/update.ps1 -SshConfig <đường dẫn ssh_config riêng>`.
Script build/push image, chạy các kiểm tra cloud và chỉ thay container app;
không thay dữ liệu, tài khoản hoặc Label Studio. SSH config cần có Host
`ekyc-full-demo`, User, IdentityFile, UserKnownHostsFile và StrictHostKeyChecking yes.

## Dừng và mở lại

`az vm deallocate -g rg-ekyc-demo -n vm-ekyc-full-demo` ngừng phí compute VM;
đĩa, IP và tài nguyên khác vẫn có thể tính phí. `az vm start` mở lại VM;
Docker tự khởi động các dịch vụ đã cấu hình `restart: unless-stopped`.
Dừng Docker trên máy cá nhân không ảnh hưởng VM. Sao lưu dữ liệu trước khi
xóa VM/ổ đĩa hoặc resource group.

Tham khảo: [Label Studio database storage](https://labelstud.io/guide/storedata),
[Azure VM billing states](https://learn.microsoft.com/azure/virtual-machines/states-billing).
