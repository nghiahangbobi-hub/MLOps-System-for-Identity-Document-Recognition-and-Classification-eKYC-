async function postJSON(path, header, data = {}, {binary = false, signal} = {}) {
  const response = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', [header]: '1'},
    body: JSON.stringify(data),
    signal
  });
  if (!response.ok) throw new Error((await response.json()).error);
  return binary ? response.blob() : response.json();
}
