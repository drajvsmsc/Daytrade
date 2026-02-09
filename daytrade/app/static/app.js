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

  // Define the display columns with custom formatting
  const displayCols = [
    { key: 'symbol', label: 'Symbol' },
    { key: 'setup', label: 'Setup' },
    { key: 'score', label: 'Score' },
    { key: 'entry', label: 'Entry' },
    { key: 'stop', label: 'Stop' },
    { key: 'target_t1', label: 'T1 (1R)' },
    { key: 'target_t2', label: 'T2 (2R)' },
    { key: 'rr', label: 'R:R' },
    { key: 'shares', label: 'Shares' },
    { key: 'daily_trend', label: 'Daily Trend' },
    { key: 'macd_confirmed', label: 'MACD' },
    { key: 'status', label: 'Status' },
    { key: 'reasons', label: 'Reasons' }
  ];

  const head = displayCols.map((c) => `<th>${c.label}</th>`).join('');
  const body = rows
    .map((row) => {
      const cells = displayCols.map((col) => {
        let value = row[col.key];
        let className = '';

        if (col.key === 'symbol') {
          return `<td><span class="symbol-badge">${value}</span></td>`;
        }

        if (col.key === 'entry' || col.key === 'stop' || col.key === 'target_t1' || col.key === 'target_t2') {
          if (value != null) {
            value = '₹' + parseFloat(value).toFixed(2);
          } else {
            value = '-';
          }
        }

        if (col.key === 'score') {
          const scoreNum = parseFloat(value);
          if (scoreNum >= 75) className = 'score-high';
          else if (scoreNum >= 60) className = 'score-medium';
          else className = 'score-low';
          value = scoreNum.toFixed(0);
        }

        if (col.key === 'rr') {
          className = parseFloat(value) >= 2 ? 'positive' : 'neutral';
          value = parseFloat(value).toFixed(1) + ':1';
        }

        if (col.key === 'daily_trend') {
          if (value === 'bullish') {
            className = 'trend-bullish';
            value = '↑ Bullish';
          } else if (value === 'bearish') {
            className = 'trend-bearish';
            value = '↓ Bearish';
          } else {
            className = 'trend-neutral';
            value = '↔ Neutral';
          }
        }

        if (col.key === 'macd_confirmed') {
          if (value === true) {
            className = 'macd-confirmed';
            value = '✓';
          } else if (value === false) {
            className = 'macd-not-confirmed';
            value = '✗';
          } else {
            value = '-';
          }
        }

        if (col.key === 'status') {
          if (value === 'accepted') {
            className = 'status-accepted';
            value = '✓ Accepted';
          } else if (value === 'candidate') {
            className = 'status-candidate';
            value = '⏳ Candidate';
          } else if (value === 'filtered') {
            className = 'status-filtered';
            value = '⊘ Filtered';
          } else if (value === 'rejected') {
            className = 'status-rejected';
            value = '✗ Rejected';
          }
        }

        if (col.key === 'reasons') {
          if (Array.isArray(value) && value.length > 0) {
            value = `<ul class="reasons-list">${value.slice(0, 3).map(r => `<li>${r}</li>`).join('')}</ul>`;
            return `<td class="reasons-cell">${value}</td>`;
          }
          value = '-';
        }

        return `<td class="${className}">${value ?? ''}</td>`;
      }).join('');

      return `<tr>${cells}</tr>`;
    })
    .join('');
  return `<table class="signal-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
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

// ============================================
// Preset Button Handling
// ============================================

let selectedPreset = 'strict';  // Default preset

const presetButtons = document.querySelectorAll('.preset-btn');
presetButtons.forEach(btn => {
  btn.addEventListener('click', () => {
    presetButtons.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedPreset = btn.dataset.preset;
    console.log('Selected preset:', selectedPreset);
  });
});

runButton.addEventListener('click', async () => {
  statusEl.textContent = 'Starting...';
  outputsEl.textContent = '';
  progressFill.style.width = '0%';
  progressText.textContent = '0%';
  progressStage.textContent = '';
  tabsEl.innerHTML = '';
  tabContent.innerHTML = '';

  const indexFilter = document.getElementById('index-filter').value;
  const payload = {
    preset: selectedPreset,
    index_filter: indexFilter
  };

  try {
    // Use preset endpoint for scanning
    const response = await fetch('/api/scan/preset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const scanId = data.scan_id;

    statusEl.textContent = `Running ${data.preset} scan...`;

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

// ============================================
// Symbol Search Functionality
// ============================================

const searchInput = document.getElementById('search-input');
const searchBtn = document.getElementById('search-btn');
const searchStatus = document.getElementById('search-status');
const searchResults = document.getElementById('search-results');

function formatNumber(num) {
  if (num >= 10000000) {
    return (num / 10000000).toFixed(2) + ' Cr';
  } else if (num >= 100000) {
    return (num / 100000).toFixed(2) + ' L';
  } else if (num >= 1000) {
    return (num / 1000).toFixed(1) + 'K';
  }
  return num.toLocaleString();
}

function renderSearchResults(data) {
  if (!data.results || data.results.length === 0) {
    return '<div class="empty">No results found for the given symbols.</div>';
  }

  const columns = [
    { key: 'symbol', label: 'Symbol' },
    { key: 'last_price', label: 'Price' },
    { key: 'change_pct', label: 'Change %' },
    { key: 'open', label: 'Open' },
    { key: 'high', label: 'High' },
    { key: 'low', label: 'Low' },
    { key: 'gap_pct', label: 'Gap %' },
    { key: 'volume', label: 'Volume' },
    { key: 'avg_volume', label: 'Avg Vol' },
    { key: 'rel_volume', label: 'Rel Vol' },
    { key: 'atr', label: 'ATR' },
  ];

  const head = columns.map((c) => `<th>${c.label}</th>`).join('');

  const body = data.results
    .map((row) => {
      const cells = columns.map((col) => {
        let value = row[col.key];
        let className = '';

        if (col.key === 'symbol') {
          return `<td><span class="symbol-badge">${value}</span></td>`;
        }

        if (col.key === 'change_pct' || col.key === 'gap_pct') {
          className = value >= 0 ? 'positive' : 'negative';
          value = (value >= 0 ? '+' : '') + value.toFixed(2) + '%';
        } else if (col.key === 'volume' || col.key === 'avg_volume') {
          value = formatNumber(value);
        } else if (col.key === 'rel_volume') {
          className = value >= 1.5 ? 'volume-high' : '';
          value = value.toFixed(2) + 'x';
        } else if (col.key === 'last_price' || col.key === 'open' || col.key === 'high' || col.key === 'low' || col.key === 'atr') {
          value = '₹' + value.toFixed(2);
        }

        return `<td class="${className}">${value}</td>`;
      }).join('');

      return `<tr>${cells}</tr>`;
    })
    .join('');

  let html = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;

  // Show errors if any
  if (data.errors && data.errors.length > 0) {
    html += `
      <div class="search-errors">
        <strong>⚠️ Could not fetch data for:</strong>
        <ul>
          ${data.errors.map((e) => `<li>${e.symbol}: ${e.error}</li>`).join('')}
        </ul>
      </div>
    `;
  }

  return html;
}

async function performSearch() {
  const symbols = searchInput.value.trim();

  if (!symbols) {
    searchStatus.className = 'search-status error';
    searchStatus.textContent = 'Please enter at least one symbol.';
    return;
  }

  searchBtn.disabled = true;
  searchStatus.className = 'search-status loading';
  searchStatus.textContent = '🔄 Fetching data...';
  searchResults.innerHTML = '';

  try {
    const response = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbols }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();

    searchStatus.className = 'search-status success';
    searchStatus.textContent = `✓ Found ${data.total_found} of ${data.total_requested} symbol(s)`;
    searchResults.innerHTML = renderSearchResults(data);
  } catch (err) {
    searchStatus.className = 'search-status error';
    searchStatus.textContent = `❌ Search failed: ${err.message}`;
    searchResults.innerHTML = '';
  } finally {
    searchBtn.disabled = false;
  }
}

searchBtn.addEventListener('click', performSearch);

// Allow Enter key to trigger search
searchInput.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') {
    performSearch();
  }
});
