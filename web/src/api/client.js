// 统一信封解包：成功取 data，失败抛 ApiError；页面不直接碰 fetch 细节。
const BASE = import.meta.env.VITE_API_BASE ?? "";

export class ApiError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "ApiError";
    this.code = code;
  }
}

async function request(path, { headers, ...options } = {}) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, {
      ...options,
      headers: { Accept: "application/json", ...headers },
    });
  } catch {
    throw new ApiError("NETWORK_ERROR", "无法连接后端服务，请先运行「启动新版.bat」再刷新页面。");
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    if (response.status >= 500) {
      throw new ApiError("SERVICE_UNAVAILABLE", "后端服务不可用，请先运行「启动新版.bat」再刷新页面。");
    }
    throw new ApiError("BAD_RESPONSE", `后端返回了无法解析的内容（HTTP ${response.status}）。`);
  }

  if (!response.ok || !body?.ok) {
    throw new ApiError(
      body?.error?.code ?? `HTTP_${response.status}`,
      body?.error?.message ?? "请求失败，请稍后重试。",
    );
  }
  return body.data;
}

const sid = (sessionId) => encodeURIComponent(sessionId);

export function fetchHealth() {
  return request("/api/health");
}

export function loadDemo(datasetId) {
  const query = datasetId ? `?dataset=${encodeURIComponent(datasetId)}` : "";
  return request(`/api/sessions/demo${query}`, { method: "POST" });
}

export function fetchDatasets() {
  return request("/api/datasets");
}

export function uploadCsv(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/sessions/upload", { method: "POST", body: form });
}

export function fetchContext(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/context`);
}

export function fetchPreview(sessionId, limit = 20, ignoreColumn = null) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (ignoreColumn) params.set("ignore_column", ignoreColumn);
  return request(`/api/sessions/${sid(sessionId)}/preview?${params.toString()}`);
}

export function fetchTargets(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/targets`);
}

export function fetchPair(sessionId, x, y) {
  const params = new URLSearchParams({ x, y });
  return request(`/api/sessions/${sid(sessionId)}/pair?${params.toString()}`);
}

export function suggestTypes(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/types/suggest`, { method: "POST" });
}

export function chooseIntent(sessionId, intent) {
  return request(`/api/sessions/${sid(sessionId)}/intent`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ intent }),
  });
}

export function fetchVariables(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/variables`);
}

export function prepareAnalysis(sessionId, payload) {
  return request(`/api/sessions/${sid(sessionId)}/prepare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchPrepared(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/prepared`);
}

export function runAnalysis(sessionId, payload = {}) {
  return request(`/api/sessions/${sid(sessionId)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function startRunJob(sessionId, payload = {}) {
  return request(`/api/sessions/${sid(sessionId)}/run/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchJob(jobId) {
  return request(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export async function runAnalysisWithProgress(sessionId, payload = {}, onProgress, interval = 250) {
  const { job_id: jobId } = await startRunJob(sessionId, payload);
  for (;;) {
    await new Promise((resolve) => setTimeout(resolve, interval));
    const job = await fetchJob(jobId);
    onProgress?.(job);
    if (job.status === "done") return job.result;
  }
}

export function fetchResult(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/result`);
}

export function fetchPanel(sessionId, payload = {}) {
  return request(`/api/sessions/${sid(sessionId)}/panel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchPanelOptions(sessionId) {
  return request(`/api/sessions/${sid(sessionId)}/panel/options`);
}

export function evaluatePanel(sessionId, alpha) {
  return request(`/api/sessions/${sid(sessionId)}/panel/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alpha }),
  });
}

export function fetchHistory(limit = 50, offset = 0) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  return request(`/api/history?${params.toString()}`);
}

export function fetchHistoryGroups(limit = 50, offset = 0) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
    grouped: "true",
  });
  return request(`/api/history?${params.toString()}`);
}

export function fetchHistoryRecord(recordId) {
  return request(`/api/history/${encodeURIComponent(recordId)}`);
}

export function interpretHistory(recordIds) {
  return request("/api/history/interpret", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ record_ids: recordIds }),
  });
}

export function applySettings(sessionId, payload) {
  return request(`/api/sessions/${sid(sessionId)}/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
