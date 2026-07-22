"use strict";

// ── State ─────────────────────────────────────────────────────────────────────
const state = {
  csvData: null,       // parsed: { headers, rows (array of arrays) }
  lastResult: null,    // RunResponse from /run
};

// ── Navigation ────────────────────────────────────────────────────────────────
function showPage(id) {
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  const navId = "nav-" + id.replace("page-", "");
  const navBtn = document.getElementById(navId);
  if (navBtn) navBtn.classList.add("active");
}

// ── Health ────────────────────────────────────────────────────────────────────
async function checkHealth(showDetail = false) {
  const res = await fetch("/health").catch(() => null);
  if (!res || !res.ok) {
    setDot("veritas", false);
    setDot("symex", false);
    setDot("simpactx", false);
    if (showDetail) renderHealthDetail({ status: "error", upstream: {} });
    return;
  }
  const data = await res.json();
  setDot("veritas", data.status === "ok");
  setDot("symex",    data.upstream?.symex    === "ok");
  setDot("simpactx", data.upstream?.simpactx === "ok");
  if (showDetail) renderHealthDetail(data);
}

function setDot(name, ok) {
  const d = document.getElementById("dot-" + name);
  if (!d) return;
  d.classList.toggle("ok", ok);
  d.classList.toggle("err", !ok);
}

function renderHealthDetail(data) {
  const box = document.getElementById("healthDetail");
  const rows = [
    { name: "veritas-api", ok: data.status === "ok" },
    { name: "symex-api",    ok: data.upstream?.symex    === "ok" },
    { name: "simpactx-api", ok: data.upstream?.simpactx === "ok" },
  ];
  box.innerHTML = rows.map(r => `
    <div style="display:flex;align-items:center;gap:10px;padding:8px 0;border-bottom:1px solid var(--border)">
      <span class="badge ${r.ok ? "badge-ok" : "badge-err"}">${r.ok ? "OK" : "DOWN"}</span>
      <span>${r.name}</span>
    </div>`).join("");
}

// ── CSV handling ──────────────────────────────────────────────────────────────
function handleCSV(input) {
  const file = input.files[0];
  if (!file) return;
  document.getElementById("uploadLabel").textContent = file.name;
  const reader = new FileReader();
  reader.onload = e => {
    const text = e.target.result;
    const lines = text.trim().split("\n");
    const headers = lines[0].split(",").map(h => h.trim().replace(/^"|"$/g, ""));
    const rows = lines.slice(1).map(l =>
      l.split(",").map(v => v.trim().replace(/^"|"$/g, ""))
    );
    state.csvData = { headers, rows };

    // Populate target selector
    const sel = document.getElementById("targetCol");
    sel.innerHTML = headers.map((h, i) => `<option value="${i}">${h}</option>`).join("");
    sel.selectedIndex = headers.length - 1;
    sel.disabled = false;

    // Preview
    renderPreview(headers, rows.slice(0, 5));
    document.getElementById("csvPreview").style.display = "block";
  };
  reader.readAsText(file);
}

function renderPreview(headers, rows) {
  const wrap = document.getElementById("previewTable");
  wrap.innerHTML = `<table>
    <thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
  </table>`;
}

// ── Config helpers ────────────────────────────────────────────────────────────
function getRunConfig() {
  return {
    sr_seed: int("cfg-sr-seed"),
    n_iterations: int("cfg-n-iter"),
    backend: val("cfg-backend"),
    n_prototypes: int("cfg-n-proto"),
    use_ef_validator: val("cfg-ef-val") === "true",
    local_max_rounds: int("cfg-max-rounds"),
    top_k_shap: int("cfg-top-k"),
  };
}

function getSRConfig() {
  const binOps = val("cfg-binary-ops").split(",").map(s => s.trim()).filter(Boolean);
  const unOps  = val("cfg-unary-ops").split(",").map(s => s.trim()).filter(Boolean);
  return {
    pysr_binary_ops: binOps.length ? binOps : ["+", "-", "*", "/"],
    pysr_unary_ops: unOps,
    pysr_parsimony: float("cfg-parsimony"),
    pysr_maxsize: int("cfg-maxsize"),
    populations: int("cfg-populations"),
  };
}

function saveConfig() {
  document.getElementById("cfg-saved").style.display = "block";
  setTimeout(() => document.getElementById("cfg-saved").style.display = "none", 2000);
}
function resetConfig() {
  document.getElementById("cfg-sr-seed").value = 0;
  document.getElementById("cfg-n-iter").value = 40;
  document.getElementById("cfg-backend").value = "pysr";
  document.getElementById("cfg-parsimony").value = 0.0032;
  document.getElementById("cfg-maxsize").value = 20;
  document.getElementById("cfg-populations").value = 15;
  document.getElementById("cfg-binary-ops").value = "+,-,*,/";
  document.getElementById("cfg-unary-ops").value = "";
  document.getElementById("cfg-n-proto").value = 3;
  document.getElementById("cfg-top-k").value = 3;
  document.getElementById("cfg-max-rounds").value = 3;
  document.getElementById("cfg-ef-val").value = "true";
}

// ── Run pipeline ──────────────────────────────────────────────────────────────
async function runPipeline() {
  clearError();
  if (!state.csvData) { showError("Please upload a CSV file first."); return; }

  const { headers, rows } = state.csvData;
  const targetIdx = int("targetCol");
  const testFrac  = float("testSplit");
  const dataSeed  = int("dataSeed");
  const instIdx   = int("instanceIdx");

  // Parse numeric data
  const featureIndices = headers.map((_, i) => i).filter(i => i !== targetIdx);
  const featureNames   = featureIndices.map(i => headers[i]);

  const allX = [], allY = [];
  for (const row of rows) {
    const yVal = parseFloat(row[targetIdx]);
    if (isNaN(yVal)) continue;
    const xRow = featureIndices.map(i => parseFloat(row[i]));
    if (xRow.some(isNaN)) continue;
    allX.push(xRow);
    allY.push(yVal);
  }

  if (allX.length < 10) { showError("Not enough numeric rows (need ≥ 10)."); return; }

  // Train/test split (deterministic shuffle by seed)
  const { X_train, y_train, X_test, y_test } = splitData(allX, allY, testFrac, dataSeed);

  if (instIdx >= X_test.length) {
    showError(`Instance index ${instIdx} out of range (test size: ${X_test.length}).`);
    return;
  }

  const payload = {
    X_train, y_train, X_test, y_test,
    instance_idx: instIdx,
    feature_names: featureNames,
    domain_context: val("domainCtx") || "Tabular regression dataset.",
    sr_config: getSRConfig(),
    run_config: getRunConfig(),
  };

  // UI state
  setStep(1);
  showLog(true);
  log("Starting VERITAS pipeline…", "info");
  log(`  Train: ${X_train.length} samples | Test: ${X_test.length} samples | Features: ${featureNames.length}`, "");
  document.getElementById("btnRun").disabled = true;
  document.getElementById("runSpinner").style.display = "inline";

  try {
    setStep(2);
    log("▶ Calling veritas /run (SR fit + explanation)…", "info");

    const resp = await fetch("/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || resp.statusText);
    }

    const result = await resp.json();
    state.lastResult = result;

    setStep(3);
    log(`✓ SR fit: ${result.sr_expression} (R²=${result.r2_test?.toFixed(4)})`, "ok");
    setStep(4);
    log(`✓ Global explanation (c*=${result.c_star}, converged=${result.sr_converged})`, "ok");
    setStep(5);
    log(`✓ Local explanation (rounds=${result.local_rounds_used}, converged=${result.local_converged})`, "ok");
    log("Pipeline complete. See Results tab.", "ok");

    renderResults(result);
    showPage("page-results");

  } catch (err) {
    showError(err.message);
    log("✗ Error: " + err.message, "err");
  } finally {
    document.getElementById("btnRun").disabled = false;
    document.getElementById("runSpinner").style.display = "none";
  }
}

// ── Render results ─────────────────────────────────────────────────────────────
function renderResults(r) {
  document.getElementById("noResults").style.display = "none";

  // SR
  show("res-sr");
  document.getElementById("res-sr-metrics").innerHTML = metrics([
    ["R² test", r.r2_test?.toFixed(4)],
    ["Complexity", r.sr_complexity],
    ["Converged", r.sr_converged ? "✅" : "❌"],
    ["Latency", r.sr_latency_s?.toFixed(1) + "s"],
  ]);
  document.getElementById("res-expr").textContent = r.sr_expression;

  // Global
  show("res-global");
  document.getElementById("res-global-metrics").innerHTML = metrics([
    ["c*", r.c_star],
    ["Converged", r.sr_converged ? "✅" : "❌"],
    ["Latency", r.sr_latency_s?.toFixed(1) + "s"],
  ]);
  renderDeltas(r.delta_per_level);
  document.getElementById("res-global-text").textContent = r.sr_explanation || "—";

  // SHAP
  show("res-shap");
  renderBarchart("res-shap-local", r.shap_local || {});
  renderBarchart("res-shap-global", r.shap_global || {});

  // Prototypes
  if (r.prototypes && r.prototypes.length) {
    show("res-protos");
    document.getElementById("res-proto-grid").innerHTML = r.prototypes.map(p => `
      <div class="proto-card">
        <div style="margin-bottom:6px">
          <span class="dist">dist=${p.distance_to_instance?.toFixed(3)}</span>
          &nbsp;→&nbsp;
          <span class="target">ŷ=${p.target_value?.toFixed(3)}</span>
        </div>
        ${Object.entries(p.feature_values || {}).map(([k,v]) =>
          `<div style="font-size:11px;color:var(--muted)">${esc(k)}: <b style="color:var(--text)">${(+v).toFixed(3)}</b></div>`
        ).join("")}
      </div>`).join("");
  }

  // Local
  show("res-local");
  document.getElementById("res-local-metrics").innerHTML = metrics([
    ["Converged", r.local_converged ? "✅" : "❌"],
    ["Rounds", r.local_rounds_used],
    ["Latency", r.local_latency_s?.toFixed(1) + "s"],
  ]);
  document.getElementById("res-local-text").textContent = r.local_explanation || "—";

  if (r.local_ef) {
    show("res-ef");
    const ef = r.local_ef;
    document.getElementById("res-ef-metrics").innerHTML = metrics([
      ["Direction acc.", ef.direction_accuracy?.toFixed(3)],
      [`Top-${ef.k} coverage`, ef.top_k_coverage?.toFixed(3)],
      ["Rank corr.", ef.rank_correlation?.toFixed(3)],
      ["Composite", ef.composite?.toFixed(3)],
    ]);
  }
}

function renderDeltas(deltas) {
  const box = document.getElementById("res-deltas");
  if (!deltas) { box.innerHTML = "—"; return; }
  const maxVal = Math.max(...Object.values(deltas).filter(v => v >= 0), 0.001);
  box.innerHTML = Object.entries(deltas).map(([key, val]) => {
    const level = key.replace("delta_", "");
    const pct = val < 0 ? 0 : Math.min(100, (val / maxVal) * 100);
    const fail = val > 0.05;
    return `<div class="delta-row">
      <div class="delta-level">${level}</div>
      <div class="delta-bar"><div class="delta-fill ${fail ? "fail" : ""}" style="width:${pct}%"></div></div>
      <div class="delta-val">${val < 0 ? "—" : val.toFixed(4)}</div>
      <div class="delta-status">${val < 0 ? "" : (fail ? "❌" : "✅")}</div>
    </div>`;
  }).join("");
}

function renderBarchart(id, obj) {
  const entries = Object.entries(obj).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v)), 0.001);
  document.getElementById(id).innerHTML = entries.map(([name, val]) => {
    const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
    return `<div class="bar-row">
      <div class="bar-label" title="${esc(name)}">${esc(name)}</div>
      <div class="bar-track"><div class="bar-fill ${val < 0 ? "neg" : ""}" style="width:${pct}%"></div></div>
      <div class="bar-val">${val.toFixed(4)}</div>
    </div>`;
  }).join("");
}

// ── UI helpers ────────────────────────────────────────────────────────────────
function metrics(pairs) {
  return pairs.map(([label, value]) => `
    <div class="metric">
      <div class="value">${value ?? "—"}</div>
      <div class="label">${label}</div>
    </div>`).join("");
}

function setStep(n) {
  for (let i = 1; i <= 5; i++) {
    const el = document.getElementById("step-" + ["data","fit","global","local","done"][i-1]);
    if (!el) continue;
    el.classList.toggle("done", i < n);
    el.classList.toggle("active", i === n);
  }
}

function showLog(visible) {
  document.getElementById("runLog").style.display = visible ? "block" : "none";
  if (visible) document.getElementById("runLog").innerHTML = "";
}

function log(msg, cls = "") {
  const box = document.getElementById("runLog");
  const div = document.createElement("div");
  div.className = "log-entry" + (cls ? " " + cls : "");
  div.textContent = msg;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function showError(msg) {
  const el = document.getElementById("runError");
  el.textContent = "Error: " + msg;
  el.style.display = "block";
}
function clearError() {
  document.getElementById("runError").style.display = "none";
}

function show(id) { document.getElementById(id).style.display = "block"; }

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function val(id) { return document.getElementById(id).value; }
function int(id) { return parseInt(document.getElementById(id).value, 10) || 0; }
function float(id) { return parseFloat(document.getElementById(id).value) || 0; }

// ── Data split ────────────────────────────────────────────────────────────────
function splitData(X, y, testFrac, seed) {
  // Simple seeded shuffle
  const n = X.length;
  const idx = Array.from({length: n}, (_, i) => i);
  let s = seed | 0;
  for (let i = n - 1; i > 0; i--) {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    const j = ((s >>> 0) % (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const nTest = Math.max(1, Math.round(n * testFrac));
  const nTrain = n - nTest;
  const trainIdx = idx.slice(0, nTrain);
  const testIdx  = idx.slice(nTrain);
  return {
    X_train: trainIdx.map(i => X[i]),
    y_train: trainIdx.map(i => y[i]),
    X_test:  testIdx.map(i => X[i]),
    y_test:  testIdx.map(i => y[i]),
  };
}

// ── Drag & drop ───────────────────────────────────────────────────────────────
const uploadZone = document.getElementById("uploadZone");
uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault();
  uploadZone.classList.remove("drag");
  const file = e.dataTransfer.files[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  document.getElementById("csvFile").files = dt.files;
  handleCSV(document.getElementById("csvFile"));
});

// ── Init ──────────────────────────────────────────────────────────────────────
checkHealth();
