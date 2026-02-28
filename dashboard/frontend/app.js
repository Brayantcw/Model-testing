/**
 * A/B Test Dashboard — Frontend Logic
 *
 * Polls the dashboard backend every 10s for stats.
 * Uses Canvas API for lightweight charts (no framework needed).
 */

const BACKEND_URL = window.BACKEND_URL || "http://localhost:8001";

// ── State ─────────────────────────────────────────────────────────────────────

const state = {
  rateHistory: { labels: [], v1: [], v2: [] },
  maxPoints: 30,
  lastTotal: 0,
  lastTs: Date.now(),
  refreshInterval: 10,
  countdown: 10,
};

// ── Iris sample data ──────────────────────────────────────────────────────────

const SAMPLES = {
  setosa:     [5.1, 3.5, 1.4, 0.2],
  versicolor: [6.0, 2.9, 4.5, 1.5],
  virginica:  [6.7, 3.1, 5.6, 2.4],
};

function loadSample(cls) {
  const [f0, f1, f2, f3] = SAMPLES[cls];
  document.getElementById("f0").value = f0;
  document.getElementById("f1").value = f1;
  document.getElementById("f2").value = f2;
  document.getElementById("f3").value = f3;
  document.getElementById("true-label").value = cls;
}

// ── Stats polling ─────────────────────────────────────────────────────────────

async function fetchStats() {
  try {
    const r = await fetch(`${BACKEND_URL}/api/stats`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return await r.json();
  } catch (e) {
    console.warn("Stats fetch failed:", e);
    return null;
  }
}

async function fetchHistory(limit = 50) {
  try {
    const r = await fetch(`${BACKEND_URL}/api/history?limit=${limit}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return await r.json();
  } catch (e) {
    console.warn("History fetch failed:", e);
    return null;
  }
}

function updateStats(stats) {
  if (!stats) return;

  const v1 = stats.v1 || {};
  const v2 = stats.v2 || {};
  const total = (v1.requests || 0) + (v2.requests || 0);
  const now = Date.now();
  const elapsed = (now - state.lastTs) / 1000;
  const rps = elapsed > 0 ? ((total - state.lastTotal) / elapsed).toFixed(1) : "0.0";
  state.lastTotal = total;
  state.lastTs = now;

  setText("total-requests", total.toLocaleString());
  setText("total-rps", `${rps} req/s`);
  setText("v1-requests", (v1.requests || 0).toLocaleString());
  setText("v2-requests", (v2.requests || 0).toLocaleString());
  setText("v1-share", `${pct(v1.traffic_share)}% share`);
  setText("v2-share", `${pct(v2.traffic_share)}% share`);
  setText("v1-latency", `${(v1.avg_latency_ms || 0).toFixed(1)}ms`);
  setText("v2-latency", `${(v2.avg_latency_ms || 0).toFixed(1)}ms`);

  // Traffic weight bars (from router config)
  const router = stats.router?.config || {};
  const w1 = Math.round((router.v1_weight ?? 0.7) * 100);
  const w2 = Math.round((router.v2_weight ?? 0.3) * 100);
  setText("v1-weight-label", `${w1}%`);
  setText("v2-weight-label", `${w2}%`);
  setStyle("v1-weight-bar", "width", `${w1}%`);
  setStyle("v2-weight-bar", "width", `${w2}%`);

  // Rate history
  const ts = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  push(state.rateHistory.labels, ts, state.maxPoints);
  push(state.rateHistory.v1, v1.requests || 0, state.maxPoints);
  push(state.rateHistory.v2, v2.requests || 0, state.maxPoints);

  drawRateChart(state.rateHistory);
  drawClassChart(v1.class_distribution || {}, v2.class_distribution || {});
}

function updateFeed(history) {
  if (!history?.events?.length) return;
  const feed = document.getElementById("feed");
  feed.innerHTML = history.events
    .slice()
    .reverse()
    .map(e => {
      const vColor = e.version === "v1" ? "#3b82f6" : "#ef4444";
      const correctIcon = e.correct === true ? "✅" : e.correct === false ? "❌" : "·";
      return `
        <div class="feed-item">
          <span class="feed-version" style="color:${vColor}">${e.version}</span>
          <span class="feed-label">${e.label}</span>
          <span class="feed-conf">${(e.confidence * 100).toFixed(0)}%</span>
          <span class="feed-latency">${e.latency_ms}ms</span>
          <span class="feed-correct">${correctIcon}</span>
        </div>`;
    })
    .join("");
}

// ── Charts ────────────────────────────────────────────────────────────────────

function drawRateChart(data) {
  const canvas = document.getElementById("rate-chart");
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = width;
  canvas.height = height || 200;

  const W = canvas.width, H = canvas.height;
  const pad = { top: 20, right: 20, bottom: 30, left: 40 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  ctx.clearRect(0, 0, W, H);

  const allVals = [...data.v1, ...data.v2];
  const maxVal = Math.max(...allVals, 1);
  const n = data.labels.length;
  if (n < 2) return;

  const xStep = plotW / (n - 1);

  function drawLine(series, color) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    series.forEach((v, i) => {
      const x = pad.left + i * xStep;
      const y = pad.top + plotH - (v / maxVal) * plotH;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Grid lines
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (i / 4) * plotH;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.fillText(Math.round(maxVal * (1 - i / 4)), 2, y + 4);
  }

  drawLine(data.v1, "#3b82f6");
  drawLine(data.v2, "#ef4444");

  // X labels
  ctx.fillStyle = "#94a3b8";
  ctx.font = "9px system-ui";
  [0, Math.floor(n / 2), n - 1].forEach(i => {
    if (data.labels[i]) {
      ctx.fillText(data.labels[i], pad.left + i * xStep - 20, H - 5);
    }
  });
}

function drawClassChart(dist1, dist2) {
  const canvas = document.getElementById("class-chart");
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = width;
  canvas.height = height || 200;
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const classes = ["setosa", "versicolor", "virginica"];
  const colors1 = ["#3b82f6", "#60a5fa", "#93c5fd"];
  const colors2 = ["#ef4444", "#f87171", "#fca5a5"];

  const pad = { top: 20, right: 20, bottom: 50, left: 40 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxVal = Math.max(
    ...classes.flatMap(c => [dist1[c] || 0, dist2[c] || 0]), 1
  );

  const groupW = plotW / classes.length;
  const barW = groupW * 0.35;

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px system-ui";

  classes.forEach((cls, i) => {
    const gx = pad.left + i * groupW;
    const v1val = dist1[cls] || 0;
    const v2val = dist2[cls] || 0;

    // v1 bar
    const h1 = (v1val / maxVal) * plotH;
    ctx.fillStyle = colors1[i];
    ctx.fillRect(gx + groupW * 0.05, pad.top + plotH - h1, barW, h1);

    // v2 bar
    const h2 = (v2val / maxVal) * plotH;
    ctx.fillStyle = colors2[i];
    ctx.fillRect(gx + groupW * 0.05 + barW + 2, pad.top + plotH - h2, barW, h2);

    // Label
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "10px system-ui";
    ctx.fillText(cls, gx + groupW * 0.1, H - 35);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9px system-ui";
    ctx.fillText(`v1:${v1val} v2:${v2val}`, gx + groupW * 0.05, H - 20);
  });

  // Y axis
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (i / 4) * plotH;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9px system-ui";
    ctx.fillText(Math.round(maxVal * (1 - i / 4)), 2, y + 4);
  }
}

// ── Prediction ────────────────────────────────────────────────────────────────

async function predict() {
  const features = ["f0", "f1", "f2", "f3"].map(id => parseFloat(document.getElementById(id).value));
  const forceVersion = document.getElementById("force-version").value || null;
  const trueLabel = document.getElementById("true-label").value || null;

  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  btn.textContent = "Predicting…";

  const resultBox = document.getElementById("predict-result");
  resultBox.style.display = "block";
  resultBox.innerHTML = "<span style='color:var(--muted)'>Running inference…</span>";

  try {
    const r = await fetch(`${BACKEND_URL}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, force_version: forceVersion, true_label: trueLabel }),
    });
    const data = await r.json();

    const vColor = data.version === "v1" ? "var(--v1)" : "var(--v2)";
    const classes = ["setosa", "versicolor", "virginica"];
    const probaHTML = classes.map(cls => {
      const p = data.probabilities?.[cls] ?? 0;
      return `<div class="proba-row">
        <span style="width:70px">${cls}</span>
        <div class="proba-bar-bg"><div class="proba-bar" style="width:${(p*100).toFixed(0)}%;background:${vColor}"></div></div>
        <span style="width:45px;text-align:right;color:var(--muted)">${(p*100).toFixed(1)}%</span>
      </div>`;
    }).join("");

    resultBox.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center">
        <div>
          <div style="font-size:0.75rem;color:var(--muted)">Model <span style="color:${vColor};font-weight:700">${data.version}</span> — ${data.algorithm}</div>
          <div class="result-label">${data.label}</div>
          <div style="font-size:0.8rem;color:var(--muted)">${(data.confidence*100).toFixed(1)}% confidence · ${data.latency_ms}ms</div>
        </div>
        ${trueLabel ? `<div style="font-size:2rem">${trueLabel === data.label ? "✅" : "❌"}</div>` : ""}
      </div>
      <div class="result-proba" style="margin-top:0.75rem">${probaHTML}</div>`;
  } catch (e) {
    resultBox.innerHTML = `<span style="color:#ef4444">Error: ${e.message}. Is the backend running?</span>`;
  }

  btn.disabled = false;
  btn.textContent = "Predict";
  await refreshDashboard();
}

// ── Traffic weights ───────────────────────────────────────────────────────────

function syncSliders(changed) {
  const v1 = document.getElementById("v1-slider");
  const v2 = document.getElementById("v2-slider");
  if (changed === "v1") v2.value = 100 - v1.value;
  else v1.value = 100 - v2.value;
  document.getElementById("v1-slider-val").textContent = `${v1.value}%`;
  document.getElementById("v2-slider-val").textContent = `${v2.value}%`;
}

function setWeights(w1, w2) {
  document.getElementById("v1-slider").value = w1;
  document.getElementById("v2-slider").value = w2;
  syncSliders("v1");
}

async function applyWeights() {
  const v1 = parseInt(document.getElementById("v1-slider").value) / 100;
  const v2 = parseInt(document.getElementById("v2-slider").value) / 100;
  try {
    await fetch(`${BACKEND_URL}/api/weights?v1_weight=${v1}&v2_weight=${v2}`, { method: "PUT" });
    await refreshDashboard();
  } catch (e) {
    alert("Failed to update weights: " + e.message);
  }
}

// ── Traffic simulation ────────────────────────────────────────────────────────

async function simulateTraffic() {
  const count = parseInt(document.getElementById("sim-count").value);
  const btn = document.getElementById("sim-btn");
  const status = document.getElementById("sim-status");
  btn.disabled = true;
  status.textContent = `Simulating ${count} requests…`;

  const entries = [
    { features: SAMPLES.setosa, true_label: "setosa" },
    { features: SAMPLES.versicolor, true_label: "versicolor" },
    { features: SAMPLES.virginica, true_label: "virginica" },
  ];

  let done = 0;
  const batch = Math.min(count, 10);

  async function sendBatch() {
    const promises = [];
    for (let i = 0; i < batch && done < count; i++, done++) {
      const entry = entries[done % entries.length];
      // Add small noise to features
      const noisy = entry.features.map(v => +(v + (Math.random() - 0.5) * 0.3).toFixed(1));
      promises.push(
        fetch(`${BACKEND_URL}/api/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ features: noisy, true_label: entry.true_label }),
        }).catch(() => null)
      );
    }
    await Promise.all(promises);
    status.textContent = `Progress: ${done}/${count}`;
    if (done < count) {
      setTimeout(sendBatch, 100);
    } else {
      status.textContent = `Done! ${count} requests sent.`;
      btn.disabled = false;
      await refreshDashboard();
    }
  }

  sendBatch();
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setStyle(id, prop, val) {
  const el = document.getElementById(id);
  if (el) el.style[prop] = val;
}

function pct(ratio) {
  return ratio != null ? (ratio * 100).toFixed(1) : "0.0";
}

function push(arr, val, max) {
  arr.push(val);
  if (arr.length > max) arr.shift();
}

// ── Main refresh loop ─────────────────────────────────────────────────────────

async function refreshDashboard() {
  const [stats, history] = await Promise.all([fetchStats(), fetchHistory(50)]);
  updateStats(stats);
  updateFeed(history);
}

function startCountdown() {
  state.countdown = state.refreshInterval;
  const timer = setInterval(() => {
    state.countdown--;
    setText("refresh-countdown", state.countdown);
    if (state.countdown <= 0) {
      clearInterval(timer);
      refreshDashboard().then(startCountdown);
    }
  }, 1000);
}

// ── Boot ──────────────────────────────────────────────────────────────────────

window.addEventListener("DOMContentLoaded", () => {
  refreshDashboard().then(startCountdown);
});
