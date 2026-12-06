const field = id => document.getElementById(id);
const batch = field('batch');
const message = field('message');
const form = field('label-form');
const submit = form.querySelector('[type=submit]');
const documentType = field('document-type');
const quality = field('quality');
const retryBatch = field('retry-batch');
const retrainBatches = new Set(['glare', 'glare-midv5gb']);
let pending = [];
let current;
let imageUrl;
let canTrain = false;
let azureBusy = false;

function updateApprovalButton() {
  field('train-reviewed').disabled = !canTrain || azureBusy;
}

const request = (action, data, binary = false, signal) =>
  postJSON('/api/label/' + action, 'X-EKYC-Label', data, {binary, signal});

async function showNext(signal) {
  current = pending[0];
  field('work').hidden = true;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  if (!current) return;
  const selection = {batch: batch.value, image_id: current.id};
  const file = await request('image', selection, true, signal);
  if (batch.value !== selection.batch || current?.id !== selection.image_id) return;
  imageUrl = URL.createObjectURL(file);
  field('label-image').src = imageUrl;
  field('image-id').textContent = current.id;
  form.reset();
  documentType.dispatchEvent(new Event('change'));
  field('work').hidden = false;
}

async function loadBatch(signal) {
  const selected = batch.value;
  current = null;
  field('work').hidden = true;
  field('export').disabled = true;
  field('train-reviewed').hidden = true;
  canTrain = false;
  field('coverage').textContent = '';
  if (!selected) return;
  message.textContent = 'Đang chuẩn bị tác vụ trong Label Studio… Bạn có thể thử lại nếu hệ thống mất quá nhiều thời gian.';
  const tasks = await request('tasks', {batch: selected}, false, signal);
  if (batch.value !== selected) return;
  pending = tasks.filter(task => !task.reviewed);
  const progress = tasks.length ? `Đã duyệt ${tasks.length - pending.length}/${tasks.length} ảnh.` : 'Lô này chưa có ảnh để gán nhãn.';
  field('export').disabled = pending.length === tasks.length;
  const train = field('train-reviewed');
  const retrain = retrainBatches.has(selected);
  train.textContent = retrain ? 'Phê duyệt và huấn luyện lại' : 'Phê duyệt dữ liệu và huấn luyện lần đầu';
  train.hidden = tasks.length === 0;
  canTrain = retrain && pending.length === 0;
  updateApprovalButton();
  if (!retrain) {
    message.textContent = 'Đang kiểm tra số lượng nhãn đã duyệt…';
    const coverage = await request('coverage', {batch: selected}, false, signal);
    if (batch.value !== selected) return;
    canTrain = coverage.missing.length === 0 && pending.length === 0;
    updateApprovalButton();
    field('coverage').textContent = coverage.missing.length
      ? 'Còn thiếu nhãn đã duyệt: ' + coverage.missing.join(', ') + '.'
      : 'Manifest có đủ bốn nhãn chất lượng trong cả ba tập.';
  }
  if (pending.length) message.textContent = 'Đang tải ảnh tiếp theo…';
  await showNext(signal);
  message.textContent = progress;
  message.dataset.state = 'good';
}

async function loadWithRetry(action, errorMessage) {
  batch.disabled = true;
  retryBatch.hidden = true;
  message.dataset.state = 'busy';
  try {
    await action(AbortSignal.timeout(60_000));
  } catch {
    message.dataset.state = 'bad';
    message.textContent = errorMessage;
    retryBatch.onclick = () => loadWithRetry(action, errorMessage);
    retryBatch.hidden = false;
  } finally {
    batch.disabled = false;
  }
}

function refreshBatch() {
  return loadWithRetry(async signal => {
    if (!batch.options.length) {
      message.textContent = 'Đang tải danh sách lô ảnh…';
      const batches = await request('batches', {}, false, signal);
      batch.replaceChildren(...batches.map(row => new Option(row.title, row.id)));
    }
    if (batch.value) await loadBatch(signal);
    else {
      message.textContent = 'Chưa có lô gán nhãn.';
      message.removeAttribute('data-state');
    }
  }, 'Chưa tải xong lô gán nhãn. Hãy thử tải lại tác vụ.');
}

function handle(action) {
  return async event => {
    event?.preventDefault();
    try {
      await action();
    } catch (error) {
      message.dataset.state = 'bad';
      message.textContent = error.message;
    }
  };
}

field('open-project').addEventListener('click', handle(async () => {
  const {url} = await request('project', {});
  window.location.assign(url);
}));

documentType.addEventListener('change', () => {
  const outside = documentType.value === 'Outside_Scope';
  field('quality-field').hidden = outside;
  quality.required = !outside;
});
batch.addEventListener('change', refreshBatch);
form.addEventListener('submit', handle(async () => {
  if (!current) return;
  submit.disabled = true;
  field('skip').disabled = true;
  try {
    const selected = batch.value;
    await request('save', {batch: selected, image_id: current.id, label: documentType.value,
      quality: quality.required ? quality.value : null});
    if (batch.value === selected) await refreshBatch();
  } finally {
    submit.disabled = false;
    field('skip').disabled = false;
  }
}));
field('skip').addEventListener('click', handle(async () => {
  if (pending.length < 2) return;
  pending.push(pending.shift());
  const progress = message.textContent;
  await loadWithRetry(async signal => {
    message.textContent = 'Đang tải ảnh tiếp theo…';
    await showNext(signal);
    message.textContent = progress;
    message.dataset.state = 'good';
  }, 'Không tải được ảnh tiếp theo. Hãy thử tải lại ảnh.');
}));
field('export').addEventListener('click', handle(async () => {
  const selected = batch.value;
  const tasks = await request('export', {batch: selected});
  const url = URL.createObjectURL(new Blob([JSON.stringify(tasks, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = `reviews-${selected}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}));
field('train-reviewed').addEventListener('click', handle(async () => {
  const initial = !retrainBatches.has(batch.value);
  const confirmation = initial ? 'Tải bộ dữ liệu 5 GB và manifest lên Azure rồi huấn luyện lần đầu?'
    : 'Đăng ký manifest đã duyệt và gửi một job huấn luyện lại trên Azure ML?';
  if (!window.confirm(confirmation)) return;
  azureBusy = true;
  updateApprovalButton();
  try {
    const state = await request('train', {batch: batch.value, confirmed: true});
    field('publication-status').textContent = azureStatusText(state);
    field('training-progress').hidden = false;
  } catch (error) {
    azureBusy = false;
    updateApprovalButton();
    throw error;
  }
}));
watchAzureStatus(state => {
  azureBusy = ['publishing', 'starting', 'submitting', 'polling', 'loading', 'deploying'].includes(state.state);
  updateApprovalButton();
  const visible = azureBusy || state.state === 'publication_failed';
  field('publication-status').textContent = visible ? azureStatusText(state) : '';
  field('publication-status').dataset.state = state.state;
  field('training-progress').hidden = !(visible || state.state === 'ready');
});
refreshBatch();

async function refreshIntake() {
  try {
    const state = await request('intake-status', {});
    field('intake-panel').hidden = false;
    field('intake-status').textContent = `Đã tiếp nhận ${state.received} ảnh; ${state.reviewed} ảnh có nhãn hợp lệ; ${state.outside} ảnh ngoài phạm vi.`;
    field('intake-train').disabled = state.reviewed === 0 || azureBusy;
  } catch (error) {
    if (!field('intake-panel').hidden) field('intake-message').textContent = error.message;
  }
}
field('intake-refresh').addEventListener('click', refreshIntake);
field('intake-train').addEventListener('click', async () => {
  if (!window.confirm('Phê duyệt nhãn do người duyệt xác nhận, đăng ký phiên bản dữ liệu và gửi job huấn luyện lại trên Azure ML? Job có thể trừ credit Azure.')) return;
  field('intake-train').disabled = true;
  try {
    await request('intake-train', {confirmed: true});
    field('intake-message').textContent = 'Đã bắt đầu đăng ký dữ liệu đã phê duyệt. Xem tiến độ tại Kết nối Azure.';
  } catch (error) {
    field('intake-message').textContent = error.message;
  }
});
window.addEventListener('focus', refreshIntake);
refreshIntake();
