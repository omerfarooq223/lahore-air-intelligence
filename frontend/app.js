// ==========================================================================
// Lahore Smog Intelligence — Client Logic (Decoupled Frontend for Vercel)
// ==========================================================================

const STORAGE_KEY = "LSI_BACKEND_URL";

async function resolveBackendUrl() {
  // 1. Injected at build time via frontend/env.js (Vercel build step)
  if (typeof window !== "undefined" && window.BACKEND_API_URL && window.BACKEND_API_URL.trim()) {
    return window.BACKEND_API_URL.trim().replace(/\/+$/, "");
  }

  // 2. Local storage override if user customized it
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored && stored.trim()) {
      return stored.trim().replace(/\/+$/, "");
    }
  } catch (e) {
    // ignore
  }

  // 3. Meta tag <meta name="backend-api-url" content="...">
  const meta = document.querySelector('meta[name="backend-api-url"]');
  if (meta && meta.content && meta.content.trim()) {
    return meta.content.trim().replace(/\/+$/, "");
  }

  // 4. Runtime resolution from Vercel Serverless Function (/api/backend-url)
  try {
    const res = await fetch("/api/backend-url", {
      headers: { "Accept": "application/json" }
    });
    if (res.ok) {
      const data = await res.json();
      if (data && data.backendUrl && data.backendUrl.trim()) {
        window.BACKEND_API_URL = data.backendUrl.trim().replace(/\/+$/, "");
        return window.BACKEND_API_URL;
      }
    }
  } catch (e) {
    // fallback
  }

  // 5. Local development fallback
  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    const port = window.location.port;
    if (host === "localhost" || host === "127.0.0.1") {
      if (port === "5001") return "";
      return "http://localhost:5001";
    }
  }

  return "";
}

function getApiBase() {
  if (typeof window !== "undefined" && window.BACKEND_API_URL && window.BACKEND_API_URL.trim()) {
    return window.BACKEND_API_URL.trim().replace(/\/+$/, "");
  }
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored && stored.trim()) return stored.trim().replace(/\/+$/, "");
  } catch (e) {}
  const meta = document.querySelector('meta[name="backend-api-url"]');
  if (meta && meta.content && meta.content.trim()) return meta.content.trim().replace(/\/+$/, "");
  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    const port = window.location.port;
    if (host === "localhost" || host === "127.0.0.1") {
      if (port === "5001") return "";
      return "http://localhost:5001";
    }
  }
  return "";
}

document.addEventListener("DOMContentLoaded", async () => {
  const queryInput = document.getElementById("query-input");
  if (queryInput) {
    queryInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey || !e.shiftKey) && e.key === "Enter") {
        e.preventDefault();
        submitQuery();
      }
    });
  }

  // Resolve Vercel environment variable and test backend connection
  await resolveBackendUrl();
  checkBackendHealth();
});

// ==========================================================================
// Backend Health & Dynamic Bootstrap
// ==========================================================================

async function checkBackendHealth() {
  const badge = document.getElementById("backend-status-badge");
  const badgeText = document.getElementById("backend-status-text");
  const spinupBanner = document.getElementById("backend-spinup-banner");
  const apiBase = await resolveBackendUrl();

  if (badge) badge.className = "status-pill status-pending";
  if (badgeText) badgeText.innerText = apiBase ? "Connecting to API..." : "Connecting to Backend...";

  // Timer to display cold-start notice if request takes > 3.5s
  const spinupTimer = setTimeout(() => {
    if (spinupBanner) spinupBanner.classList.remove("is-hidden");
  }, 3500);

  try {
    const bootstrapUrl = apiBase ? `${apiBase}/api/bootstrap` : "/api/bootstrap";
    const res = await fetch(bootstrapUrl, {
      method: "GET",
      headers: { "Accept": "application/json" },
    });

    clearTimeout(spinupTimer);
    if (spinupBanner) spinupBanner.classList.add("is-hidden");

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const data = await res.json();
    if (badge) badge.className = "status-pill status-connected";
    if (badgeText) {
      badgeText.innerText = apiBase ? "Backend: Connected (Render)" : "Backend: Connected";
    }

    // Sync bootstrap state
    syncBootstrapData(data);
  } catch (err) {
    clearTimeout(spinupTimer);
    console.warn("Backend connection check failed:", err.message);

    if (badge) badge.className = "status-pill status-error";
    if (badgeText) badgeText.innerText = "Backend: Offline (Click to configure)";

    if (spinupBanner) {
      spinupBanner.classList.remove("is-hidden");
      spinupBanner.innerHTML = `
        <div class="spinup-content" style="width: 100%;">
          <strong>Backend Not Reached</strong>
          <span>Could not connect to backend at <code>${escapeHtml(apiBase || "current origin")}</code>. If your Render backend is sleeping or at a custom URL, <a href="javascript:void(0)" onclick="openBackendModal()" style="color: #ea580c; font-weight: 600; text-decoration: underline;">click here to configure or test the URL</a>.</span>
        </div>
      `;
    }
  }
}

function syncBootstrapData(data) {
  // 1. Forecast model status
  const fcBadge = document.getElementById("forecast-status-badge");
  const fcText = document.getElementById("forecast-status-text");
  if (fcBadge && fcText) {
    if (data.forecast_configured) {
      fcBadge.className = "status-pill status-active";
      fcText.innerText = "Forecast Model: Connected";
    } else {
      fcBadge.className = "status-pill status-idle";
      fcText.innerText = "Forecast Model: Unconfigured (Strict Document Mode)";
    }
  }

  // 2. Documents library
  if (Array.isArray(data.documents) && data.documents.length > 0) {
    const heading = document.getElementById("docs-count-heading");
    if (heading) heading.innerText = `Active Document Library (${data.documents.length} Files)`;

    const container = document.getElementById("doc-list-container");
    if (container) {
      container.innerHTML = "";
      data.documents.forEach((doc) => {
        const item = document.createElement("div");
        item.className = "doc-item-row";
        item.onclick = () => viewDoc(doc.id);
        item.innerHTML = `
          <span class="doc-badge ${doc.is_superseded ? "doc-superseded" : "doc-current"}">
            ${escapeHtml(doc.id)}
          </span>
          <div class="doc-item-meta">
            <span class="doc-item-title">${escapeHtml(doc.title)}</span>
            <span class="doc-item-auth">
              ${escapeHtml(doc.authority || "")}
              ${doc.is_superseded ? `(Superseded by ${escapeHtml(doc.replaced_by || "")})` : ""}
            </span>
          </div>
        `;
        container.appendChild(item);
      });
    }
  }
}

// ==========================================================================
// Query Handling
// ==========================================================================

function setQuery(text) {
  const input = document.getElementById("query-input");
  if (!input) return;
  input.value = text.trim();
  submitQuery();
}

function buildFromSelectors() {
  const area = document.getElementById("area-select").value;
  const date = document.getElementById("date-select").value;
  const input = document.getElementById("query-input");

  if (!area && !date) {
    alert("Please select at least an area or a date first.");
    return;
  }

  if (area && date) {
    input.value = `What is the forecast for ${area} on ${date}, and what precautions are recommended?`;
  } else if (area) {
    input.value = `Forecast and advice for ${area}`;
  } else {
    input.value = `What are the smog guidelines for ${date}?`;
  }
  input.focus();
}

async function submitQuery() {
  const input = document.getElementById("query-input");
  const question = input.value.trim();
  if (!question) return;

  const emptyState = document.getElementById("state-empty");
  const loadingState = document.getElementById("state-loading");
  const resultState = document.getElementById("state-result");
  const submitBtn = document.getElementById("submit-btn");

  // Show loading
  emptyState.classList.add("is-hidden");
  resultState.classList.add("is-hidden");
  loadingState.classList.remove("is-hidden");
  submitBtn.disabled = true;

  const apiBase = getApiBase();
  const url = apiBase ? `${apiBase}/api/ask` : "/api/ask";

  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }

    const data = await res.json();
    renderResult(data);
  } catch (err) {
    console.error("Query failed:", err);
    alert(`Could not process query: ${err.message}\nCheck your backend API connection in the top header if running on Vercel.`);
    loadingState.classList.add("is-hidden");
    emptyState.classList.remove("is-hidden");
  } finally {
    submitBtn.disabled = false;
  }
}

function renderResult(data) {
  const loadingState = document.getElementById("state-loading");
  const resultState = document.getElementById("state-result");

  loadingState.classList.add("is-hidden");
  resultState.classList.remove("is-hidden");

  // 1. Question Text
  document.getElementById("res-question-text").innerText = data.question || "";

  // 2. Forecast Section
  const forecastCard = document.getElementById("res-forecast-card");
  const forecastBody = document.getElementById("res-forecast-body");
  const hazardousBadge = document.getElementById("res-hazardous-badge");

  const answer = data.answer || "";
  const hasForecastCalled = Boolean(data.forecast_called);

  // Check if forecast lines exist in answer
  const fcMatch = answer.match(/Forecast:[\s\S]*?(?=(?:Guidance from the current documents:|Maujooda documents|$))/i);

  if (hasForecastCalled && fcMatch) {
    forecastCard.classList.remove("is-hidden");
    const fcText = fcMatch[0].trim();
    forecastBody.innerText = fcText;

    if (fcText.includes("HAZARDOUS") || fcText.includes("KHATARNAK")) {
      hazardousBadge.className = "badge badge-hazardous";
      hazardousBadge.innerText = "HAZARDOUS (≥ 165 µg/m³)";
    } else if (fcText.includes("unavailable") || fcText.includes("nahi di")) {
      hazardousBadge.className = "badge badge-unavail";
      hazardousBadge.innerText = "UNAVAILABLE";
    } else {
      hazardousBadge.className = "badge badge-moderate";
      hazardousBadge.innerText = "NOT HAZARDOUS (< 165 µg/m³)";
    }
  } else if (answer.includes("forecast tool is not connected") || answer.includes("deployment mein forecast tool juda hua nahi")) {
    forecastCard.classList.remove("is-hidden");
    forecastBody.innerText = "The forecast tool is not connected in this deployment. No synthetic data is guessed or fabricated.";
    hazardousBadge.className = "badge badge-unavail";
    hazardousBadge.innerText = "UNCONFIGURED";
  } else {
    forecastCard.classList.add("is-hidden");
  }

  // 3. Advisory Answer Body
  const answerBody = document.getElementById("res-answer-body");
  answerBody.innerHTML = formatAnswerText(answer);

  // 4. Cited Sources
  const sourcesContainer = document.getElementById("res-sources-container");
  sourcesContainer.innerHTML = "";
  const sources = data.sources || [];
  const docDetails = data.doc_details || {};

  if (sources.length === 0) {
    sourcesContainer.innerHTML = `<div class="source-item-card" style="color: var(--text-muted); font-size: 0.8rem;">No documents cited for this query (e.g. out of scope, refusal, or ungrounded).</div>`;
  } else {
    sources.forEach((docId) => {
      const doc = docDetails[docId] || { id: docId, title: "Official Document", authority: "Govt. of Punjab" };
      const row = document.createElement("div");
      row.className = "source-item-card";
      row.innerHTML = `
        <div class="source-left">
          <span class="doc-badge doc-current">${doc.id}</span>
          <div class="source-meta">
            <span class="source-title">${escapeHtml(doc.title)}</span>
            <span class="source-authority">${escapeHtml(doc.authority || "")}</span>
          </div>
        </div>
        <button type="button" class="btn-inspect" onclick="viewDoc('${doc.id}')">
          Inspect Text
        </button>
      `;
      sourcesContainer.appendChild(row);
    });
  }

  // 5. Audit Trace Details
  const traceBody = document.getElementById("res-trace-body");
  const trace = data.trace || {};
  traceBody.innerText = JSON.stringify({
    question_id: data.question_id,
    route: trace.route,
    detected_language: trace.lang,
    forecast_tool_executed: data.forecast_called,
    covered_areas_matched: trace.covered,
    unsupported_places: trace.unsupported,
    target_dates: trace.dates,
    injection_detected: trace.injection_flagged,
    cited_sources_count: sources.length,
  }, null, 2);
}

function formatAnswerText(text) {
  let safe = escapeHtml(text);
  // Highlight document citation tags [DOC-xx]
  safe = safe.replace(/\[(DOC-\d{2})\]/g, (match, p1) => {
    return `<button type="button" class="doc-badge doc-current" style="cursor: pointer; display: inline-block; vertical-align: middle;" onclick="viewDoc('${p1}')">${p1}</button>`;
  });
  return safe;
}

function escapeHtml(str) {
  if (!str) return "";
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// ==========================================================================
// Document Viewer Modal
// ==========================================================================

async function viewDoc(docId) {
  const modal = document.getElementById("doc-modal");
  const titleEl = document.getElementById("modal-doc-title");
  const idEl = document.getElementById("modal-doc-id");
  const metaEl = document.getElementById("modal-doc-meta");
  const contentEl = document.getElementById("modal-doc-content");

  idEl.innerText = docId;
  titleEl.innerText = "Loading document...";
  metaEl.innerHTML = "";
  contentEl.innerHTML = "<div class='loading-spinner'></div>";
  modal.classList.remove("is-hidden");

  const apiBase = getApiBase();
  const url = apiBase ? `${apiBase}/api/documents/${docId}` : `/api/documents/${docId}`;

  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Document not found");
    const data = await res.json();

    titleEl.innerText = data.title;
    idEl.className = data.superseded ? "doc-badge doc-superseded" : "doc-badge doc-current";

    metaEl.innerHTML = `
      <div><strong>Authority:</strong> ${escapeHtml(data.authority)}</div>
      <div><strong>Published:</strong> ${escapeHtml(data.published || "N/A")}</div>
      <div><strong>Status:</strong> ${escapeHtml(data.status)}</div>
      ${data.superseded ? `<div style="color: var(--color-hazardous);"><strong>Superseded by:</strong> ${escapeHtml(data.replaced_by || "")}</div>` : ""}
    `;

    contentEl.innerHTML = "";
    (data.chunks || []).forEach((c) => {
      const chunkDiv = document.createElement("div");
      chunkDiv.className = "modal-chunk";

      let html = "";
      if (c.heading) html += `<div class="modal-chunk-head">${escapeHtml(c.heading)}</div>`;
      if (c.lead) html += `<div class="modal-chunk-lead">${escapeHtml(c.lead)}</div>`;
      if (c.items && c.items.length) {
        c.items.forEach((it) => {
          html += `<div class="modal-chunk-item">• ${escapeHtml(it)}</div>`;
        });
      }
      chunkDiv.innerHTML = html;
      contentEl.appendChild(chunkDiv);
    });
  } catch (err) {
    titleEl.innerText = "Error";
    contentEl.innerText = `Could not load document: ${err.message}`;
  }
}

function closeDocModal() {
  const modal = document.getElementById("doc-modal");
  if (modal) modal.classList.add("is-hidden");
}

// ==========================================================================
// Backend Configuration Modal
// ==========================================================================

function openBackendModal() {
  const modal = document.getElementById("backend-modal");
  const input = document.getElementById("backend-url-input");
  const statusEl = document.getElementById("backend-test-status");

  if (input) {
    input.value = localStorage.getItem(STORAGE_KEY) || getApiBase();
  }
  if (statusEl) {
    statusEl.innerHTML = "";
    statusEl.className = "config-test-status";
  }
  if (modal) modal.classList.remove("is-hidden");
}

function closeBackendModal() {
  const modal = document.getElementById("backend-modal");
  if (modal) modal.classList.add("is-hidden");
}

async function testBackendConnection() {
  const input = document.getElementById("backend-url-input");
  const statusEl = document.getElementById("backend-test-status");
  const url = (input.value || "").trim().replace(/\/+$/, "");

  statusEl.className = "config-test-status pending";
  statusEl.innerText = "Testing connection...";

  const t0 = performance.now();
  try {
    const testUrl = url ? `${url}/health` : "/health";
    const res = await fetch(testUrl, { method: "GET" });
    const elapsed = Math.round(performance.now() - t0);

    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    statusEl.className = "config-test-status success";
    statusEl.innerText = `✓ Connected! Server responded in ${elapsed}ms (${data.service || "Healthy"}).`;
  } catch (err) {
    statusEl.className = "config-test-status error";
    statusEl.innerText = `✕ Connection failed: ${err.message}`;
  }
}

function saveBackendUrl() {
  const input = document.getElementById("backend-url-input");
  const url = (input.value || "").trim().replace(/\/+$/, "");

  try {
    if (url) {
      localStorage.setItem(STORAGE_KEY, url);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch (e) {
    console.warn("Could not save to localStorage", e);
  }

  closeBackendModal();
  checkBackendHealth();
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeDocModal();
    closeBackendModal();
  }
});
