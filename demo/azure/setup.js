const byId = id => document.getElementById(id);
const login = byId('login');
const logout = byId('logout');
const message = byId('message');
const device = byId('device');
const subscription = byId('subscription');
const resourceGroup = byId('resource-group');
const workspace = byId('workspace');
const modelJob = byId('model-job');
const reuseForm = byId('reuse-model');
const reuseButton = reuseForm.querySelector('button');
const reuseFeedback = byId('reuse-feedback');
const trainButton = byId('train').querySelector('button');
const region = byId('region');
const groups = new Map();
const deleteSubscription = byId('delete-subscription');
const deleteGroup = byId('delete-group');
const deleteForm = byId('delete-resource-group');
let inventory;
let reusingModel = false;
let requestingTraining = false;
let bootState;

async function request(action, data = {}) {
  const response = await fetch('/api/azure-setup/' + action, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-EKYC-Azure-Setup': '1'},
    body: JSON.stringify(data)
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error);
  return body.result;
}

function fill(select, values, placeholder) {
  select.replaceChildren(new Option(placeholder, ''), ...values.map(([id, name]) => new Option(name, id)));
  select.disabled = !values.length;
}

async function report(action) {
  try {
    await action();
  } catch (error) {
    message.textContent = error.message;
  }
}

async function status() {
  const state = await request('status');
  device.hidden = !state.code;
  byId('code').textContent = state.code || '';
  login.disabled = state.state === 'pending' || state.state === 'unavailable';
  login.hidden = state.state === 'connected';
  logout.hidden = state.state !== 'connected';
  byId('options').hidden = state.state !== 'connected';
  byId('azure-command').hidden = state.state !== 'unavailable';
  if (state.state === 'pending') {
    message.textContent = 'Đang chờ bạn hoàn tất đăng nhập trên Microsoft.';
    setTimeout(() => report(status), 1500);
  } else if (state.state === 'connected') {
    message.textContent = 'Đã đăng nhập Azure.';
    await refreshCatalog();
  } else if (state.state === 'failed') {
    message.textContent = 'Đăng nhập chưa hoàn tất. Hãy thử lại.';
  } else if (state.state === 'unavailable') {
    message.textContent = 'Chạy lệnh trên để bật Kết nối Azure, sau đó tải lại trang.';
  }
}

login.addEventListener('click', () => report(async () => {
  byId('options').hidden = true;
  await request('login');
  await status();
}));

logout.addEventListener('click', () => report(async () => {
  logout.disabled = true;
  try {
    await request('logout');
    await status();
    message.textContent = 'Đã đăng xuất Azure.';
  } finally {
    logout.disabled = false;
  }
}));

async function refreshCatalog() {
  const catalog = await request('catalog');
  groups.clear();
  for (const sub of catalog) {
    for (const item of sub.workspaces) {
      const key = JSON.stringify([sub.id, item.group]);
      if (!groups.has(key)) groups.set(key, {name: item.group + ' · ' + sub.name, workspaces: []});
      groups.get(key).workspaces.push([item.name, item.name]);
    }
  }
  fill(resourceGroup, Array.from(groups, ([key, group]) => [key, group.name]),
    groups.size ? 'Chọn Resource Group' : 'Chưa có Resource Group chứa workspace');
  fill(workspace, [], 'Chọn workspace');
  resetJobs();
  fill(subscription, catalog.map(row => [row.id, row.name]), 'Chọn subscription');
  fill(deleteSubscription, catalog.map(row => [row.id, row.name]), 'Chọn subscription');
  fill(deleteGroup, [], 'Chọn Resource Group');
  clearInventory();
}
resourceGroup.addEventListener('change', () => {
  fill(workspace, groups.get(resourceGroup.value)?.workspaces || [], 'Chọn workspace');
  resetJobs();
});

function selectedScope() {
  const [subscriptionId, group] = JSON.parse(resourceGroup.value);
  return {subscription: subscriptionId, group, workspace: workspace.value};
}

workspace.addEventListener('change', () => report(async () => {
  resetJobs();
  if (!workspace.value) return;
  const scope = selectedScope();
  await request('select-workspace', scope);
  message.textContent = 'Đã kết nối workspace với trang Vận hành.';
  try {
    const jobs = await request('completed-jobs', scope);
    if (workspace.value && JSON.stringify(selectedScope()) === JSON.stringify(scope)) {
      byId('completed-jobs').replaceChildren(...jobs.map(job => new Option(job)));
    }
  } catch {
    if (workspace.value && JSON.stringify(selectedScope()) === JSON.stringify(scope)) {
      showReuseFeedback('Chưa tải được danh sách. Bạn vẫn có thể nhập tên job trực tiếp.', 'warn');
    }
  }
}));

function updateModelActions() {
  modelJob.disabled = !workspace.value || reusingModel;
  reuseButton.disabled = modelJob.disabled || !modelJob.value.trim() || requestingTraining;
  trainButton.disabled = !workspace.value || reusingModel || requestingTraining
    || !['unconfigured', 'configured', 'failed', 'ready'].includes(bootState);
}

function showReuseFeedback(text, state) {
  reuseFeedback.textContent = text;
  reuseFeedback.dataset.state = state;
}

function resetJobs() {
  modelJob.value = '';
  byId('completed-jobs').replaceChildren();
  byId('reuse-predict').hidden = true;
  showReuseFeedback('', '');
  updateModelActions();
}

modelJob.addEventListener('input', updateModelActions);
reuseForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (reuseButton.disabled) return;
  const data = {...selectedScope(), job: modelJob.value.trim()};
  reusingModel = true;
  workspace.disabled = resourceGroup.disabled = true;
  updateModelActions();
  byId('reuse-predict').hidden = true;
  showReuseFeedback('Đang tải và kiểm tra bundle từ Azure…', 'busy');
  try {
    const {active} = await request('reuse-job', data);
    showReuseFeedback('Đã kích hoạt: ' + active.name, 'good');
    byId('reuse-predict').hidden = false;
  } catch (error) {
    showReuseFeedback(error.message, 'bad');
  } finally {
    reusingModel = false;
    workspace.disabled = resourceGroup.disabled = false;
    updateModelActions();
  }
});

subscription.addEventListener('change', () => report(async () => {
  fill(region, [], 'Chọn region');
  const selected = subscription.value;
  if (!selected) return;
  const values = await request('locations', {subscription: selected});
  if (subscription.value === selected) fill(region, values.map(row => [row.name, row.label]), 'Chọn region');
}));

function handleSubmit(form, loading, action) {
  form.addEventListener('submit', event => {
    event.preventDefault();
    const button = form.querySelector('button');
    button.disabled = true;
    message.textContent = loading;
    report(action).finally(() => { button.disabled = false; });
  });
}

function clearInventory() {
  inventory = null;
  deleteForm.hidden = true;
  byId('delete-confirmation').value = '';
}

deleteSubscription.addEventListener('change', () => report(async () => {
  clearInventory();
  fill(deleteGroup, [], 'Chọn Resource Group');
  const subscriptionId = deleteSubscription.value;
  if (!subscriptionId) return;
  const names = await request('groups', {subscription: subscriptionId});
  if (deleteSubscription.value === subscriptionId) {
    fill(deleteGroup, names.map(name => [name, name]), 'Chọn Resource Group');
  }
}));
deleteGroup.addEventListener('change', clearInventory);

handleSubmit(byId('inspect-group'), 'Đang kiểm tra tài nguyên Azure…', async () => {
  clearInventory();
  const selection = {subscription: deleteSubscription.value, group: deleteGroup.value};
  const result = await request('group-inventory', selection);
  if (selection.subscription !== deleteSubscription.value || selection.group !== deleteGroup.value) return;
  inventory = result;
  byId('group-summary').textContent = `${result.group} · ${result.region} · ${result.resources.length} tài nguyên`;
  byId('group-resources').replaceChildren(...result.resources.map(row => {
    const item = document.createElement('li');
    item.textContent = row.name + ' · ' + row.type;
    return item;
  }));
  deleteForm.hidden = false;
  message.textContent = 'Kiểm tra danh sách trước khi xác nhận xóa.';
});

handleSubmit(deleteForm, 'Azure đang xóa workspace và Resource Group…', async () => {
  const confirmation = byId('delete-confirmation').value;
  if (!inventory || confirmation !== inventory.group) throw new Error('Tên Resource Group xác nhận chưa khớp.');
  const {subscription, group, revision} = inventory;
  clearInventory();
  const result = await request('delete-group', {subscription, group, revision, confirmation});
  await refreshCatalog();
  message.textContent = 'Azure đã xác nhận xóa Resource Group ' + result.group + '.';
});

byId('train').addEventListener('submit', async event => {
  event.preventDefault();
  if (trainButton.disabled) return;
  requestingTraining = true;
  updateModelActions();
  message.textContent = 'Đang tìm compute, dataset và manifest trong workspace…';
  try {
    const boot = await request('configure-boot', selectedScope());
    bootState = boot.state;
    message.textContent = 'Đã yêu cầu huấn luyện mô hình mới.';
  } catch (error) {
    message.textContent = error.message;
  } finally {
    requestingTraining = false;
    updateModelActions();
  }
});
handleSubmit(byId('create'), 'Azure đang tạo workspace. Quá trình này có thể mất vài phút…', async () => {
  const created = await request('create', {
    subscription: subscription.value, group: byId('group').value.trim(),
    workspace: byId('name').value.trim(), region: region.value, confirmed: byId('confirm').checked
  });
  message.textContent = 'Workspace đã sẵn sàng: ' + created.name + ' · ' + created.group;
  byId('confirm').checked = false;
  await refreshCatalog();
});
report(status);
watchAzureStatus(boot => {
  bootState = boot.state;
  updateModelActions();
  byId('boot-status').textContent = azureStatusText(boot);
  byId('boot-status').dataset.state = boot.state;
  byId('predict').hidden = boot.state !== 'ready';
  byId('configured').hidden = !boot.configured;
  if (boot.resources) {
    for (const key of ['group', 'workspace', 'compute', 'source', 'manifest']) {
      byId('configured-' + key).textContent = boot.resources[key] || 'Chưa cấu hình';
    }
  }
});
