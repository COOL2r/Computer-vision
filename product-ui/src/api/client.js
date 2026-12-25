/** Same-origin API client for the local Python product service. */
const DEFAULT_BASE_URL = "/api/v1";

export function createApiClient(baseUrl = DEFAULT_BASE_URL) {
  async function request(path, options = {}) {
    const response = await fetch(`${baseUrl}${path}`, {
      ...options,
      headers: { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...options.headers },
    });
    const payload = response.status === 204 ? null : await response.json().catch(() => null);
    if (!response.ok) {
      const message = payload?.error?.message || `API request failed (${response.status})`;
      throw new Error(message);
    }
    return payload;
  }

  return {
    getCapabilities: () => request("/capabilities"),
    listJobs: () => request("/jobs"),
    createJob: ({ file, config }) => {
      const body = new FormData();
      body.append("video", file);
      body.append("config", JSON.stringify(config));
      return request("/jobs", { method: "POST", body });
    },
    getJob: (jobId) => request(`/jobs/${encodeURIComponent(jobId)}`),
    cancelJob: (jobId) => request(`/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
    retryJob: (jobId) => request(`/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" }),
    getJobResult: (jobId) => request(`/jobs/${encodeURIComponent(jobId)}/result`),
  };
}
