// Thin client for the LunarLens API.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

// A session that ends mid-visit (expired, signed out elsewhere, guest link
// withdrawn) sends the visitor to sign in and back here afterwards.
export function toSignIn() {
  location.assign(`/login?next=${encodeURIComponent(location.pathname + location.hash)}`);
}

async function parse(res) {
  if (res.status === 401) {
    toSignIn();
    throw new ApiError("Your session has ended. Sign in again.", 401);
  }
  if (res.ok) return res.status === 204 ? null : res.json();
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (body && body.detail) {
      detail = typeof body.detail === "string" ? body.detail : body.detail.map((d) => d.msg).join("; ");
    }
  } catch { /* not JSON */ }
  throw new ApiError(detail, res.status);
}

export const getJSON = (url) => fetch(url, { headers: { Accept: "application/json" } }).then(parse);

export const postJSON = (url, body) => fetch(url, {
  method: "POST",
  headers: { "Content-Type": "application/json", Accept: "application/json" },
  body: JSON.stringify(body),
}).then(parse);

export const postForm = (url, form) => fetch(url, { method: "POST", body: form }).then(parse);

/**
 * Submit a job and follow its events until it finishes.
 * handlers: { progress, sensor, queued } receive event data.
 * Resolves with the `done` data; rejects with { message, hint } on `failed`.
 */
export async function runJob(form, handlers = {}) {
  const job = await postForm("/api/jobs", form);
  handlers.created && handlers.created(job);
  return new Promise((resolve, reject) => {
    const source = new EventSource(`/api/jobs/${job.job_id}/events`);
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      source.close();              // the server closes too; do not let EventSource reconnect and replay
      fn(value);
    };
    for (const name of ["queued", "progress", "sensor"]) {
      source.addEventListener(name, (e) => handlers[name] && handlers[name](JSON.parse(e.data)));
    }
    source.addEventListener("done", (e) => finish(resolve, { ...JSON.parse(e.data), job }));
    source.addEventListener("failed", (e) => finish(reject, JSON.parse(e.data)));
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) {
        finish(reject, { message: "Lost connection to the engine while the run was in progress.", hint: "Check that the server is still running, then run again." });
      }
    };
  });
}
