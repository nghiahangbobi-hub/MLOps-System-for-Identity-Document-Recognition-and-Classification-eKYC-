const field = id => document.getElementById(id);
const batch = field('batch');
const message = field('message');
const form = field('label-form');
const submit = form.querySelector('[type=submit]');
const documentType = field('document-type');
const quality = field('quality');
let pending = [];
let current;
let imageUrl;
let canTrain = false;
let azureBusy = false;

function updateApprovalButton() {
  field('train-reviewed').disabled = !canTrain || azureBusy;
}

async function request(action, data, binary = false) {
  const response = await fetch('/api/label/' + action, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-EKYC-Label': '1'},
    body: JSON.stringify(data)
  });
  if (!response.ok) throw new Error((await response.json()).error);
  return binary ? response.blob() : response.json();
}

async function showNext() {
  current = pending[0];
  field('work').hidden = true;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  if (!current) return;
  const selection = {batch: batch.value, image_id: current.id};
  const file = await request('image', selection, true);
  if (batch.value !== selection.batch || current?.id !== selection.image_id) return;
  imageUrl = URL.createObjectURL(file);
  field('label-image').src = imageUrl;
  field('image-id').textContent = current.id;
  form.reset();
  documentType.dispatchEvent(new Event('change'));
  field('work').hidden = false;
}

async function loadBatch() {
  const selected = batch.value;
  current = null;
  field('work').hidden = true;
  field('export').disabled = true;
  field('train-reviewed').hidden = true;
  canTrain = false;
  field('coverage').textContent = '';
  if (!selected) return;
  message.textContent = 'Đang chuẩn bị tác vụ trong Label Studio…';
  const tasks = await request('tasks', {batch: selected});
  if (batch.value !== selected) return;
  pending = tasks.filter(task => !task.reviewed);
  message.textContent = `Đã duyệt ${tasks.length - pending.length}/${tasks.length} ảnh.`;
  field('export').disabled = pending.length === tasks.length;
  const train = field('train-reviewed');
  train.textContent = selected === 'glare' ? 'Phê duyệt và huấn luyện lại' : 'Phê duyệt dữ liệu và huấn luyện lần đầu';
  train.hidden = tasks.length === 0;
  canTrain = selected === 'glare' && pending.length === 0;
  updateApprovalButton();
  if (selected !== 'glare') {
    const coverage = await request('coverage', {batch: selected});
    if (batch.value !== selected) return;
    canTrain = coverage.missing.length === 0 && pending.length === 0;
    updateApprovalButton();
    field('coverage').textContent = coverage.missing.length
      ? 'Còn thiếu nhãn đã duyệt: ' + coverage.missing.join(', ') + '.'
      : 'Manifest có đủ bốn nhãn chất lượng trong cả ba tập.';
  }
  await showNext();
}

function handle(action) {
  return async event => {
    event?.preventDefault();
    try {
      await action();
    } catch (error) {
      message.textContent = error.message;
    }
  };
}

documentType.addEventListener('change', () => {
  const outside = documentType.value === 'Outside_Scope';
  field('quality-field').hidden = outside;
  quality.required = !outside;
});
batch.addEventListener('change', handle(loadBatch));
form.addEventListener('submit', handle(async () => {
  if (!current) return;
  submit.disabled = true;
  field('skip').disabled = true;
  try {
    const selected = batch.value;
    await request('save', {batch: selected, image_id: current.id, label: documentType.value,
      quality: quality.required ? quality.value : null});
    if (batch.value === selected) await loadBatch();
  } finally {
    submit.disabled = false;
    field('skip').disabled = false;
  }
}));
field('skip').addEventListener('click', handle(async () => {
  if (pending.length < 2) return;
  pending.push(pending.shift());
  await showNext();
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
  const initial = batch.value !== 'glare';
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
  azureBusy = ['publishing', 'starting', 'submitting', 'polling', 'loading'].includes(state.state);
  updateApprovalButton();
  const visible = azureBusy || state.state === 'publication_failed';
  field('publication-status').textContent = visible ? azureStatusText(state) : '';
  field('publication-status').dataset.state = state.state;
  field('training-progress').hidden = !(visible || state.state === 'ready');
});
handle(async () => {
  const batches = await request('batches', {});
  batch.replaceChildren(...batches.map(row => new Option(row.title, row.id)));
  if (batches.length) await loadBatch();
  else message.textContent = 'Chưa có lô gán nhãn.';
})();
