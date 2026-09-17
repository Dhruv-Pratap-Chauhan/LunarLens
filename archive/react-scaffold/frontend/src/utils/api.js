const API_BASE = '/api';

export async function registerImages(sourceFile, referenceFile, params) {
  const formData = new FormData();
  formData.append('source', sourceFile);
  formData.append('reference', referenceFile);
  if (params) {
    formData.append('params', JSON.stringify(params));
  }
  
  const res = await fetch(`${API_BASE}/register`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    throw new Error('Failed to register images');
  }
  return res.json();
}

export async function runQuickDemo() {
  const res = await fetch(`${API_BASE}/demo/quick`, {
    method: 'POST',
  });
  if (!res.ok) {
    throw new Error('Failed to run quick demo');
  }
  return res.json();
}

export async function runFusion() {
  const res = await fetch(`${API_BASE}/demo/fusion`, {
    method: 'POST',
  });
  if (!res.ok) {
    throw new Error('Failed to run fusion demo');
  }
  return res.json();
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`, {
    method: 'GET',
  });
  if (!res.ok) {
    throw new Error('API health check failed');
  }
  return res.json();
}
