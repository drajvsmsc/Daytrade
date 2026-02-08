const runButton = document.getElementById('run');
const statusEl = document.getElementById('status');
const outputsEl = document.getElementById('outputs');
const strategyCount = document.getElementById('strategy-count');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const progressStage = document.getElementById('progress-stage');
const tabsEl = document.getElementById('tabs');
const tabContent = document.getElementById('tab-content');

let pollTimer = null;

function renderTable(rows) {
  if (!rows || rows.length === 0) {
    return '<div class="empty">No results.</div>';
  }
  const columns = Object.keys(rows[0]);
  const head = columns.map((c) => `<th>${c}</th>`).join('');
  const body = rows
    .map(
      (row) =>
        `<tr>${columns
          .map((c) => `<td>${row[c] ?? ''}</td>`)
          .join('')}</tr>`
    )
    .join('');
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function buildTabs(results) {
  tabsEl.innerHTML = '';
  tabContent.innerHTML = '';
  const strategies = Object.keys(results || {});
  strategyCount.textContent = strategies.length;
  if (strategies.length === 0) {
    tabContent.innerHTML = '<div class="empty">No strategies returned.</div>';
    return;
  }

  strategies.forEach((strategy, index) => {
    const button = document.createElement('button');
    button.textContent = strategy;
    button.className = index === 0 ? 'tab active' : 'tab';
    button.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
      button.classList.add('active');
      tabContent.innerHTML = renderTable(results[strategy]);
    });
    tabsEl.appendChild(button);
  });

  tabContent.innerHTML = renderTable(results[strategies[0]]);
}

function updateProgress(progress, status) {
  const percent = Math.round((progress.percent || 0) * 100);
  progressFill.style.width = `${percent}%`;
  progressText.textContent = `${percent}% • ${progress.completed || 0}/${progress.total || 0}`;
  progressStage.textContent = progress.stage || '';
  statusEl.textContent = status || 'running';
}

async function pollStatus(scanId) {
  const response = await fetch(`/api/scan/${scanId}/status`);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  const data = await response.json();
  updateProgress(data.progress || {}, data.status);

  if (data.status === 'complete') {
    buildTabs(data.results || {});
    outputsEl.textContent = JSON.stringify(data.outputs || {}, null, 2);
    clearInterval(pollTimer);
  }

  if (data.status === 'failed') {
    progressText.textContent = 'Scan failed';
    progressStage.textContent = data.error || 'Unknown error';
    clearInterval(pollTimer);
  }
}

runButton.addEventListener('click', async () => {
  statusEl.textContent = 'Starting...';
  outputsEl.textContent = '';
  progressFill.style.width = '0%';
  progressText.textContent = '0%';
  progressStage.textContent = '';
  tabsEl.innerHTML = '';
  tabContent.innerHTML = '';

  const providerMode = document.querySelector('input[name="provider"]:checked').value;
  const payload = { provider_mode: providerMode };

  try {
    const response = await fetch('/api/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const scanId = data.scan_id;

    if (pollTimer) {
      clearInterval(pollTimer);
    }

    pollTimer = setInterval(() => {
      pollStatus(scanId).catch((err) => {
        progressStage.textContent = err.message;
      });
    }, 2000);
  } catch (err) {
    statusEl.textContent = `Scan failed: ${err.message}`;
  }
});
