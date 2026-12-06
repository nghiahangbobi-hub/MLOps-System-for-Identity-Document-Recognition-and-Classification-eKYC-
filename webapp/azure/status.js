function azureStatusText(state) {
  const labels = {
    publishing: state.step,
    publication_failed: state.step,
    starting: 'Đang kiểm tra kết nối Azure.',
    needs_login: 'Hãy đăng nhập Microsoft để tiếp tục.',
    submitting: 'Đang gửi job Azure ML.',
    polling: state.azure_status,
    loading: 'Đang tải bundle từ job đã hoàn tất.',
    deploying: 'Đang triển khai và kiểm tra Azure Endpoint.',
    ready: state.endpoint ? `Endpoint ${state.endpoint} đang phục vụ qua ${state.deployment}.` :
      (state.activated === false ? 'Job đã hoàn tất; bundle được lưu để xem xét. Giữ mô hình đang phục vụ.' : 'Mô hình đã sẵn sàng.'),
    failed: state.error,
    configured: 'Đã lưu cấu hình huấn luyện. Chọn thao tác bên dưới.',
    unconfigured: state.error || 'Chưa cấu hình huấn luyện.'
  };
  return [labels[state.state], state.job].filter(Boolean).join(' · ');
}

function watchAzureStatus(render) {
  async function poll() {
    try {
      const response = await fetch('/api/azure-setup/boot', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-EKYC-Azure-Setup': '1'},
        body: '{}'
      });
      if (response.status === 503) return;
      if (response.ok) render((await response.json()).result);
    } catch {
      // Keep the last status visible through a temporary disconnect.
    }
    setTimeout(poll, 4000);
  }
  poll();
}
