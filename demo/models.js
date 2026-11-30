const form = document.querySelector('#activate-model');
const select = document.querySelector('#local-model');
const activate = form.querySelector('button');
const refresh = document.querySelector('#refresh-models');
const feedback = document.querySelector('#model-feedback');
const predict = document.querySelector('#test-model');
const sources = {local: 'Bundle trên máy', azure: 'Job Azure', endpoint: 'Endpoint dự đoán'};

function showFeedback(text, state) {
  feedback.textContent = text;
  feedback.dataset.state = state;
}

function showModel({active, error}) {
  const name = document.querySelector('#model-name');
  name.textContent = active?.name ?? 'Chưa có mô hình';
  name.dataset.ready = String(Boolean(active));
  document.querySelector('#model-detail').textContent = active
    ? [sources[active.source], active.quality === false ? 'Chỉ phân loại giấy tờ' : ''].filter(Boolean).join(' · ')
    : error || 'Chọn một bundle trên máy hoặc một job Azure đã hoàn tất.';
  predict.hidden = !active;
}

async function request(action, data = {}) {
  const response = await fetch('/api/models/' + action, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-EKYC-Model': '1'},
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

async function loadCatalog() {
  refresh.disabled = true;
  activate.disabled = true;
  showFeedback('', '');
  try {
    const catalog = await request('catalog');
    showModel(catalog);
    const selected = select.value;
    select.replaceChildren(new Option(catalog.bundles.length ? 'Chọn bundle' : 'Chưa tìm thấy bundle', ''));
    for (const id of catalog.bundles) {
      const slash = id.indexOf('/');
      const folder = id.slice(slash + 1);
      const source = id.startsWith('archive/') ? 'Đã lưu trên máy' : 'Kết quả chạy';
      select.add(new Option(folder === '.' ? source : `${folder} · ${source}`, id));
    }
    select.value = catalog.bundles.includes(selected) ? selected : catalog.active?.id || '';
    select.disabled = !catalog.bundles.length;
  } catch (error) {
    showFeedback(error.message || 'Không tải được danh sách bundle.', 'bad');
  } finally {
    refresh.disabled = false;
    activate.disabled = !select.value;
  }
}

select.addEventListener('change', () => { activate.disabled = !select.value; });
refresh.addEventListener('click', loadCatalog);
form.addEventListener('submit', async event => {
  event.preventDefault();
  const id = select.value;
  if (!id || activate.disabled) return;
  select.disabled = activate.disabled = refresh.disabled = true;
  showFeedback('Đang kiểm tra và nạp bundle…', 'busy');
  try {
    showModel(await request('activate', {id}));
    showFeedback('Đã kích hoạt mô hình. Bạn có thể kiểm tra ảnh.', 'good');
  } catch (error) {
    showFeedback(error.message || 'Chưa kích hoạt được mô hình.', 'bad');
  } finally {
    select.disabled = activate.disabled = refresh.disabled = false;
  }
});
loadCatalog();
