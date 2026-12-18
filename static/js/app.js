/* ============================================================
   SmartBuy Frontend Application Engine
   ============================================================ */

let currentProducts = [];
let activeCategory = 'all';
let comparedProductIds = new Set();
let priceChartInstance = null;
let demandChartInstance = null;
let edaDecisionChartInstance = null;
let edaQuartilesChartInstance = null;
let searchDebounceTimer = null;
let currentHistoryRecent = [];
let currentHistory26Yr = [];
let currentFairPrice = 0;
let currentCurrency = 'INR';

// Currency symbol helper - Always Indian Rupee (₹)
function getCurrencySymbol(curr) {
  return '₹';
}

// Format numbers in Indian numbering system (e.g. ₹13,499, ₹1,24,900)
function formatPrice(val, curr) {
  if (val === undefined || val === null || isNaN(val)) return 'N/A';
  const num = Number(val);
  const formatted = num.toLocaleString('en-IN', {
    minimumFractionDigits: num % 1 === 0 ? 0 : 2,
    maximumFractionDigits: 2
  });
  return `₹${formatted}`;
}

// Initialize on DOM Ready
document.addEventListener('DOMContentLoaded', () => {
  initEventListeners();
  loadCategories();
  loadProducts('', 'all');
  loadCompareCount();
});

// Setup event listeners
function initEventListeners() {
  const searchInput = document.getElementById('main-search-input');
  searchInput.addEventListener('input', (e) => {
    clearTimeout(searchDebounceTimer);
    searchDebounceTimer = setTimeout(() => {
      handleSearch();
    }, 350);
  });

  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      handleSearch();
    }
  });

  // Keyboard shortcut '/'
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== searchInput) {
      e.preventDefault();
      searchInput.focus();
      searchInput.select();
    } else if (e.key === 'Escape') {
      closeProductModal();
      closeCompareModal();
    }
  });
}

// Tab Switching
function switchTab(tabName) {
  document.querySelectorAll('.nav-tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

  const btn = document.getElementById(`tab-btn-${tabName}`);
  const view = document.getElementById(`view-${tabName}`);

  if (btn) btn.classList.add('active');
  if (view) view.classList.add('active');

  if (tabName === 'eda') {
    loadEDAData();
  }
}

// Load Categories & Hero Cards
async function loadCategories() {
  try {
    const res = await fetch('/api/categories');
    const data = await res.json();
    const container = document.getElementById('category-showcase-container');
    container.innerHTML = '';

    data.categories.forEach(cat => {
      const card = document.createElement('div');
      card.className = 'category-showcase-card';
      card.onclick = () => filterCategory(cat.name);

      card.innerHTML = `
        <img src="${cat.image}" class="category-card-img" alt="${cat.name} Showcase" />
        <div class="category-card-overlay">
          <div class="category-card-title">
            <span>${cat.name === 'Electronics' ? '⚡' : (cat.name === 'Food' ? '🥦' : '💄')}</span>
            <span>${cat.name}</span>
          </div>
          <div class="category-card-meta">
            <span>${cat.count} Tracked Items</span>
            <span>Avg: ${cat.symbol}${cat.avg_price}</span>
          </div>
        </div>
      `;
      container.appendChild(card);
    });
  } catch (err) {
    console.error('Failed to load categories:', err);
  }
}

// Category filter button click
function filterCategory(catName, btnElement) {
  activeCategory = catName;
  document.querySelectorAll('.category-chip').forEach(c => {
    if (c.getAttribute('data-cat') === catName) {
      c.classList.add('active');
    } else {
      c.classList.remove('active');
    }
  });

  const query = document.getElementById('main-search-input').value.trim();
  loadProducts(query, activeCategory);
}

// Quick Search from Trending Pills
function quickSearch(term) {
  const input = document.getElementById('main-search-input');
  input.value = term;
  handleSearch();
}

// Perform Search & Category Detection
async function handleSearch() {
  const query = document.getElementById('main-search-input').value.trim();
  await loadProducts(query, activeCategory);
}

// Fetch products from API
async function loadProducts(query = '', category = 'all') {
  const grid = document.getElementById('products-grid');
  const countBadge = document.getElementById('catalog-count-badge');
  const banner = document.getElementById('category-detection-banner');
  const catPill = document.getElementById('detected-cat-pill');
  const catName = document.getElementById('detected-cat-name');
  const catIcon = document.getElementById('detected-cat-icon');
  const catConf = document.getElementById('detected-cat-confidence');

  grid.innerHTML = '<div style="grid-column:1/-1; text-align:center; padding:40px; color:var(--text-muted);">Running neural search & ML valuation...</div>';

  try {
    const res = await fetch(`/api/search?q=${encodeURIComponent(query)}&category=${encodeURIComponent(category)}`);
    const data = await res.json();
    currentProducts = data.products;

    countBadge.textContent = `${data.results_count} products found`;

    // Show AI Category Detection banner if query exists
    if (query) {
      banner.style.display = 'flex';
      const detCat = data.detected_category;
      catName.textContent = detCat;
      catIcon.textContent = detCat === 'Electronics' ? '⚡' : (detCat === 'Food' ? '🥦' : '💄');
      catConf.textContent = `(${Math.round(data.category_confidence * 100)}% ML confidence)`;
      
      // If user had a different category selected (e.g. Food while searching for Vivo),
      // auto-sync the active chip to the detected category to match the results
      if (activeCategory !== 'all' && activeCategory !== detCat) {
        activeCategory = detCat;
        document.querySelectorAll('.category-chip').forEach(c => {
          if (c.getAttribute('data-cat') === detCat) {
            c.classList.add('active');
          } else {
            c.classList.remove('active');
          }
        });
      }
    } else {
      banner.style.display = 'none';
    }

    renderProductsGrid(currentProducts);
  } catch (err) {
    console.error('Search error:', err);
    grid.innerHTML = '<div style="grid-column:1/-1; text-align:center; padding:40px; color:var(--avoid-red);">Error loading products.</div>';
  }
}

// Render Products Grid
function renderProductsGrid(products) {
  const grid = document.getElementById('products-grid');
  grid.innerHTML = '';

  if (!products || products.length === 0) {
    grid.innerHTML = '<div style="grid-column:1/-1; text-align:center; padding:50px; color:var(--text-secondary);">No products match your criteria. Try another keyword.</div>';
    return;
  }

  products.forEach(p => {
    try {
      const card = document.createElement('div');
      card.className = 'product-card';
      card.onclick = (e) => {
        // Don't trigger modal if compare button was clicked
        if (e.target.closest('.btn-card-compare')) return;
        openProductModal(p.id);
      };

      const isCompared = comparedProductIds.has(p.id);
      const decision = p.decision || 'WAIT';
      const decisionIcon = decision === 'BUY' ? '🟢' : (decision === 'WAIT' ? '🟡' : '🔴');
      const curr = p.currency || 'INR';
      
      const currentPrice = Number(p.current_price) || 0;
      const fairPrice = Number(p.fair_price) || currentPrice || 1;
      
      // Valuation calculation
      const delta = Math.round(((currentPrice - fairPrice) / (fairPrice + 1e-5)) * 100);
      const deltaClass = delta <= 0 ? 'positive' : 'negative';
      const deltaSign = delta > 0 ? `+${delta}%` : `${delta}%`;

      const trendDir = p.trend_direction || 'Stable';
      const trendPct = (p.trend_pct !== undefined && p.trend_pct !== null) ? p.trend_pct : 0;
      const trendArrow = trendDir === 'Rising' ? '↗' : (trendDir === 'Falling' ? '↘' : '→');
      const trendClass = trendDir === 'Rising' ? 'positive' : (trendDir === 'Falling' ? 'negative' : 'neutral');

      // Provenance Badge metadata
      const prov = p.source_provenance || {};
      const provClass = prov.badge_type === 'live' ? 'prov-live' : 'prov-baseline';
      const provIcon = prov.badge_type === 'live' ? '🟢' : '🏛️';
      const provText = prov.badge_text || (prov.source_platform ? `${prov.source_platform} • Live` : 'Historical Baseline');

      card.innerHTML = `
        <div>
          <div class="product-card-top">
            <span class="category-tag ${p.category || ''}">${p.category || 'General'}</span>
            <span class="decision-badge ${decision}">
              ${decisionIcon} ${decision} (${p.decision_score || 70}%)
            </span>
          </div>

          <h3 class="product-title" title="${p.name || ''}">${p.name || 'Product'}</h3>
          <div class="product-origin">${p.brand_or_origin || 'SmartBuy'} · ${p.unit || '1 Unit'}</div>
          <div class="product-prov-pill ${provClass}">${provIcon} ${provText}</div>

          <div class="product-price-box">
            <div class="price-row-main">
              <span class="current-price">${formatPrice(currentPrice, curr)}</span>
              <span class="fair-price-label">Fair: <span class="fair-price-val">${formatPrice(fairPrice, curr)}</span></span>
            </div>
            <div class="price-unit-desc">List/MRP: ${formatPrice(p.mrp_or_max || currentPrice, curr)} · Condition: ${p.condition || 'New'}</div>
          </div>

          <div class="card-metrics-row">
            <div class="metric-pill">
              <div class="metric-pill-label">Valuation</div>
              <div class="metric-pill-val ${deltaClass}">${deltaSign}</div>
            </div>
            <div class="metric-pill">
              <div class="metric-pill-label">Demand Score</div>
              <div class="metric-pill-val neutral">${p.demand_score || 50}/100</div>
            </div>
            <div class="metric-pill">
              <div class="metric-pill-label">Trend (30d)</div>
              <div class="metric-pill-val ${trendClass}">
                ${trendArrow} ${trendPct}%
              </div>
            </div>
          </div>
        </div>

        <div class="card-actions-row">
          <button class="btn-card-details" onclick="openProductModal('${p.id}')">Analyze Dossier</button>
          <button class="btn-card-compare ${isCompared ? 'active' : ''}" onclick="toggleCompare('${p.id}')" title="Add to Compare">
            ${isCompared ? '✓ Compared' : '+ Compare'}
          </button>
        </div>
      `;

      grid.appendChild(card);
    } catch (cardErr) {
      console.error('Error rendering product card:', cardErr, p);
    }
  });
}

// Sorting
function applySorting() {
  const val = document.getElementById('sort-selector').value;
  let sorted = [...currentProducts];

  if (val === 'demand') {
    sorted.sort((a, b) => b.demand_score - a.demand_score);
  } else if (val === 'price-asc') {
    sorted.sort((a, b) => a.current_price - b.current_price);
  } else if (val === 'price-desc') {
    sorted.sort((a, b) => b.current_price - a.current_price);
  } else if (val === 'savings') {
    sorted.sort((a, b) => (b.fair_price - b.current_price) - (a.fair_price - a.current_price));
  }

  renderProductsGrid(sorted);
}

// Product Dossier Modal
let currentModalProductId = null;

async function refreshCurrentProductLivePrice() {
  if (!currentModalProductId) return;
  const btn = document.getElementById('btn-refresh-live-price');
  const icon = document.getElementById('refresh-spin-icon');
  if (icon) icon.classList.add('spin-active');
  if (btn) btn.disabled = true;

  try {
    const res = await fetch(`/api/product/${currentModalProductId}/refresh-live`, { method: 'POST' });
    const data = await res.json();
    if (data.status === 'success') {
      await openProductModal(currentModalProductId);
    }
  } catch (err) {
    console.error('Failed to refresh live price:', err);
  } finally {
    if (icon) icon.classList.remove('spin-active');
    if (btn) btn.disabled = false;
  }
}

async function openProductModal(productId) {
  currentModalProductId = productId;
  const modal = document.getElementById('product-modal');
  modal.classList.add('open');

  try {
    const res = await fetch(`/api/product/${productId}`);
    const data = await res.json();
    const p = data.product;
    const curr = p.currency || 'INR';

    document.getElementById('modal-category-tag').className = `category-tag ${p.category}`;
    document.getElementById('modal-category-tag').textContent = p.category;
    document.getElementById('modal-sku-tag').textContent = p.sku;
    document.getElementById('modal-product-title').textContent = p.name;
    document.getElementById('modal-product-origin').textContent = `${p.brand_or_origin} · ${p.subcategory} · ${p.unit}`;

    // Source Provenance Badge
    const prov = p.source_provenance || {};
    const provBadge = document.getElementById('modal-provenance-badge');
    if (provBadge) {
      provBadge.className = `source-badge ${prov.badge_type === 'live' ? 'live-badge' : 'baseline-badge'}`;
      provBadge.innerHTML = `${prov.badge_type === 'live' ? '<span class="pulse-dot"></span>' : '🏛️'} ${prov.badge_text || 'Historical Baseline'}`;
    }

    // Decision Hero
    const hero = document.getElementById('modal-decision-hero');
    hero.className = `decision-hero-card ${p.decision}`;
    document.getElementById('modal-decision-icon').textContent = p.decision === 'BUY' ? '🟢' : (p.decision === 'WAIT' ? '🟡' : '🔴');
    document.getElementById('modal-decision-text').textContent = `RECOMMENDATION: ${p.decision} NOW`;
    document.getElementById('modal-decision-confidence').textContent = `(${p.decision_score}% model confidence)`;
    document.getElementById('modal-decision-rationale').textContent = p.decision_rationale;
    document.getElementById('modal-target-buy-price').textContent = formatPrice(data.market_analysis.target_buy_price, curr);

    // 4-Stat Box
    document.getElementById('modal-current-price').textContent = formatPrice(p.current_price, curr);
    document.getElementById('modal-unit-label').textContent = p.unit;
    document.getElementById('modal-fair-price').textContent = formatPrice(p.fair_price, curr);
    document.getElementById('modal-fair-range').textContent = `Band: ${formatPrice(p.fair_price_low, curr)} - ${formatPrice(p.fair_price_high, curr)}`;
    
    const delta = data.market_analysis.delta_pct;
    document.getElementById('modal-valuation-delta').textContent = delta > 0 ? `+${delta}%` : `${delta}%`;
    document.getElementById('modal-valuation-delta').style.color = delta <= 0 ? 'var(--buy-green)' : 'var(--avoid-red)';
    document.getElementById('modal-valuation-status').textContent = data.market_analysis.valuation_status;
    document.getElementById('modal-demand-score').textContent = `${p.demand_score} / 100`;
    document.getElementById('modal-price-trend').textContent = `Trajectory: ${p.trend_direction} (${p.trend_pct}%)`;

    // ML Card
    document.getElementById('modal-ml-algo-name').textContent = data.ml_metrics.model_name;
    document.getElementById('modal-ml-r2').textContent = data.ml_metrics.r2_score;
    document.getElementById('modal-ml-mae').textContent = `${data.ml_metrics.mae} ${curr}`;
    document.getElementById('modal-ml-features').textContent = data.ml_metrics.features.join(' · ');

    // Merchants List
    const merchContainer = document.getElementById('modal-merchants-list');
    merchContainer.innerHTML = '';
    const merchs = p.top_merchants_or_markets || [];
    if (merchs.length === 0) {
      merchContainer.innerHTML = '<div style="color:var(--text-muted); font-size:13px;">Single market direct quotes available.</div>';
    } else {
      merchs.forEach(m => {
        const item = document.createElement('div');
        item.className = 'merchant-item';
        item.innerHTML = `
          <div class="merchant-name">
            <span>🏪</span>
            <span>${m.name}</span>
          </div>
          <div class="merchant-price">${formatPrice(m.price, curr)}</div>
        `;
        merchContainer.appendChild(item);
      });
    }

    currentHistoryRecent = data.history || [];
    currentHistory26Yr = data.history_26yr || [];
    currentFairPrice = p.fair_price;
    currentCurrency = curr;

    // 26-Year timeline button display
    const btn26yr = document.getElementById('btn-timeline-26yr');
    const btnRecent = document.getElementById('btn-timeline-recent');
    if (currentHistory26Yr && currentHistory26Yr.length > 0) {
      btn26yr.style.display = 'inline-flex';
      btn26yr.textContent = `📅 26-Year Trend (2001–2026)`;
    } else {
      btn26yr.style.display = 'none';
    }
    btnRecent.classList.add('active');
    btn26yr.classList.remove('active');
    document.getElementById('chart-timeline-subtext').textContent = 'Recent APMC / Market Observations';

    // Render Charts
    renderProductCharts(data.history, p.fair_price, curr);

  } catch (err) {
    console.error('Failed to load product details:', err);
  }
}

function switchTimelineMode(mode) {
  const btnRecent = document.getElementById('btn-timeline-recent');
  const btn26yr = document.getElementById('btn-timeline-26yr');
  const subtext = document.getElementById('chart-timeline-subtext');

  if (mode === '26yr') {
    btn26yr.classList.add('active');
    btnRecent.classList.remove('active');
    subtext.textContent = '26 Annual Datasets Aggregated (2001 to 2026) · All Mandi Records Ingested';
    render26YearChart(currentHistory26Yr, currentCurrency);
  } else {
    btnRecent.classList.add('active');
    btn26yr.classList.remove('active');
    subtext.textContent = 'Recent APMC / Market Observations';
    renderProductCharts(currentHistoryRecent, currentFairPrice, currentCurrency);
  }
}

function render26YearChart(history26, curr) {
  if (!history26 || history26.length === 0) return;
  const years = history26.map(h => h.year.toString());
  const avgPrices = history26.map(h => h.avg_price);
  const minPrices = history26.map(h => h.min_price);
  const maxPrices = history26.map(h => h.max_price);

  const priceCtx = document.getElementById('modal-price-chart').getContext('2d');
  if (priceChartInstance) priceChartInstance.destroy();

  priceChartInstance = new Chart(priceCtx, {
    type: 'line',
    data: {
      labels: years,
      datasets: [
        {
          label: 'Annual Average Modal Price (2001-2026)',
          data: avgPrices,
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.15)',
          fill: true,
          tension: 0.3,
          borderWidth: 3,
          pointRadius: 4,
          pointHoverRadius: 6,
          pointBackgroundColor: '#34d399'
        },
        {
          label: 'Annual Max Rate Band',
          data: maxPrices,
          borderColor: 'rgba(244, 63, 94, 0.6)',
          borderDash: [4, 4],
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false
        },
        {
          label: 'Annual Min Rate Band',
          data: minPrices,
          borderColor: 'rgba(6, 182, 212, 0.6)',
          borderDash: [4, 4],
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 11.5 } }
        },
        tooltip: {
          callbacks: {
            title: (items) => `Year ${items[0].label} (All APMC Mandis)`,
            label: (ctx) => `${ctx.dataset.label}: ${formatPrice(ctx.raw, curr)}`
          }
        }
      },
      scales: {
        x: {
          ticks: { color: '#64748b', maxTicksLimit: 14, font: { size: 11 } },
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        },
        y: {
          ticks: {
            color: '#64748b',
            font: { size: 11 },
            callback: (v) => `${getCurrencySymbol(curr)}${v}`
          },
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      }
    }
  });
}

function closeProductModal() {
  document.getElementById('product-modal').classList.remove('open');
}

// Render Modal Charts (Price History + Demand Timeline)
function renderProductCharts(history, fairPrice, curr) {
  if (!history || history.length === 0) return;

  const dates = history.map(h => h.date);
  const prices = history.map(h => h.price);
  const demands = history.map(h => h.volume_or_demand);

  // Price History Chart
  const priceCtx = document.getElementById('modal-price-chart').getContext('2d');
  if (priceChartInstance) priceChartInstance.destroy();

  const fairLine = dates.map(() => fairPrice);
  const pointColors = history.map(h => h.is_live_snapshot ? '#10b981' : '#818cf8');
  const pointRadii = history.map(h => h.is_live_snapshot ? 6 : 2.5);

  priceChartInstance = new Chart(priceCtx, {
    type: 'line',
    data: {
      labels: dates,
      datasets: [
        {
          label: 'Market Price',
          data: prices,
          borderColor: '#6366f1',
          backgroundColor: 'rgba(99, 102, 241, 0.1)',
          fill: true,
          tension: 0.35,
          borderWidth: 2.5,
          pointRadius: pointRadii,
          pointBackgroundColor: pointColors,
          pointBorderColor: pointColors
        },
        {
          label: 'ML Fair Price Benchmark',
          data: fairLine,
          borderColor: '#06b6d4',
          borderDash: [5, 5],
          borderWidth: 2,
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 11.5 } }
        },
        tooltip: {
          callbacks: {
            title: (items) => {
              const h = history[items[0].dataIndex];
              return (h && h.is_live_snapshot) ? `🟢 ${h.date} (${h.source})` : items[0].label;
            },
            label: (ctx) => {
              const h = history[ctx.dataIndex];
              const tag = (h && h.is_live_snapshot) ? 'Live Market Snapshot: ' : `${ctx.dataset.label}: `;
              return `${tag}${formatPrice(ctx.raw, curr)}`;
            }
          }
        }
      },
      scales: {
        x: {
          ticks: { color: '#64748b', maxTicksLimit: 6, font: { size: 11 } },
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        },
        y: {
          ticks: {
            color: '#64748b',
            font: { size: 11 },
            callback: (v) => `${getCurrencySymbol(curr)}${v}`
          },
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      }
    }
  });

  // Demand / Arrival Volume Chart
  const demandCtx = document.getElementById('modal-demand-chart').getContext('2d');
  if (demandChartInstance) demandChartInstance.destroy();

  demandChartInstance = new Chart(demandCtx, {
    type: 'bar',
    data: {
      labels: dates,
      datasets: [
        {
          label: 'Volume / Demand Index',
          data: demands,
          backgroundColor: 'rgba(168, 85, 247, 0.55)',
          borderRadius: 4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 11.5 } }
        }
      },
      scales: {
        x: {
          ticks: { color: '#64748b', maxTicksLimit: 5, font: { size: 11 } },
          grid: { display: false }
        },
        y: {
          ticks: { color: '#64748b', font: { size: 11 } },
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      }
    }
  });
}

// Compare System
function toggleCompare(productId) {
  if (comparedProductIds.has(productId)) {
    comparedProductIds.delete(productId);
  } else {
    if (comparedProductIds.size >= 4) {
      alert('You can compare a maximum of 4 products simultaneously.');
      return;
    }
    comparedProductIds.add(productId);
  }

  loadCompareCount();
  renderProductsGrid(currentProducts);
}

function loadCompareCount() {
  document.getElementById('compare-counter').textContent = comparedProductIds.size;
}

async function openCompareModal() {
  if (comparedProductIds.size === 0) {
    alert('Please select at least 1 or more products to compare by clicking "+ Compare" on any product card.');
    return;
  }

  const modal = document.getElementById('compare-modal');
  modal.classList.add('open');

  try {
    const ids = Array.from(comparedProductIds).join(',');
    const res = await fetch(`/api/compare?ids=${ids}`);
    const data = await res.json();
    renderComparisonTable(data.products);
  } catch (err) {
    console.error('Failed to load comparison data:', err);
  }
}

function closeCompareModal() {
  document.getElementById('compare-modal').classList.remove('open');
}

function clearComparison() {
  comparedProductIds.clear();
  loadCompareCount();
  closeCompareModal();
  renderProductsGrid(currentProducts);
}

function renderComparisonTable(products) {
  const headerRow = document.getElementById('compare-header-row');
  const tbody = document.getElementById('compare-body');

  headerRow.innerHTML = '<th>Attribute</th>';
  tbody.innerHTML = '';

  products.forEach(p => {
    headerRow.innerHTML += `
      <th style="min-width:180px;">
        <div style="font-size:14px; font-weight:700; color:#fff;">${p.name}</div>
        <div style="font-size:11.5px; color:var(--text-muted);">${p.brand_or_origin}</div>
      </th>
    `;
  });

  const attributes = [
    { label: 'Category', fn: p => `<span class="category-tag ${p.category}">${p.category}</span>` },
    { label: 'Current Price', fn: p => `<strong style="font-size:16px;">${formatPrice(p.current_price, p.currency)}</strong>` },
    { label: 'ML Fair Price', fn: p => `<span style="color:var(--accent-cyan); font-weight:700;">${formatPrice(p.fair_price, p.currency)}</span>` },
    { label: 'Recommendation', fn: p => `<span class="decision-badge ${p.decision}">${p.decision} (${p.decision_score}%)</span>` },
    { label: 'Valuation Delta', fn: p => {
      const d = Math.round(((p.current_price - p.fair_price)/(p.fair_price + 1e-5))*100);
      return `<span style="color:${d<=0?'var(--buy-green)':'var(--avoid-red)'}; font-weight:700;">${d>0?`+${d}%`:`${d}%`}</span>`;
    }},
    { label: 'Demand Index', fn: p => `${p.demand_score} / 100` },
    { label: 'Price Volatility', fn: p => `${p.volatility_score}%` },
    { label: 'Price Momentum', fn: p => `${p.trend_direction} (${p.trend_pct}%)` },
    { label: 'Condition / Unit', fn: p => `${p.condition} · ${p.unit}` }
  ];

  attributes.forEach(attr => {
    let rowHtml = `<td><strong>${attr.label}</strong></td>`;
    products.forEach(p => {
      rowHtml += `<td>${attr.fn(p)}</td>`;
    });
    tbody.innerHTML += `<tr>${rowHtml}</tr>`;
  });
}

// Pipeline Simulation Visualizer
function runPipelineSimulation(queryText) {
  const logConsole = document.getElementById('pipeline-live-log');
  logConsole.innerHTML = '';

  const addLog = (text, cls = '') => {
    const div = document.createElement('div');
    div.className = `log-line ${cls}`;
    div.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
    logConsole.appendChild(div);
    logConsole.scrollTop = logConsole.scrollHeight;
  };

  const nodes = [
    { id: 'node-user', text: `1. USER initiated search for "${queryText}"`, cls: 'log-highlight' },
    { id: 'node-search', text: `2. Query tokenized and sanitized into n-grams`, cls: '' },
    { id: 'node-matching', text: `3. Running TF-IDF Vectorizer & Fuzzy Title Matching`, cls: '' },
    { id: 'node-category-id', text: `4. Multinomial Naive Bayes classified query category`, cls: 'log-success' },
    { id: 'node-cleaning', text: `5. Applying IQR outlier filters & standardizing dates`, cls: '' },
    { id: 'node-features', text: `6. Feature Engineering: discount %, volatility, momentum MA30/90`, cls: 'log-highlight' },
    { id: 'node-eda', text: `7. EDA: Calculating quartiles, price spreads & arrival density`, cls: '' },
    { id: 'node-market-analysis', text: `8. ML Regression Price Model: Computing Fair Market Value`, cls: 'log-success' },
    { id: 'node-decision', text: `9. Multi-factor Decision Engine evaluated: BUY / WAIT / AVOID`, cls: 'log-success' },
    { id: 'node-dashboard-view', text: `10. Visual Dashboard updated with real-time interactive widgets`, cls: 'log-highlight' }
  ];

  // Highlight category subnode based on query
  const qLower = queryText.toLowerCase();
  document.querySelectorAll('.tree-subnode').forEach(s => s.classList.remove('active'));
  if (qLower.includes('onion') || qLower.includes('food') || qLower.includes('wheat')) {
    document.getElementById('subnode-food').classList.add('active');
  } else if (qLower.includes('serum') || qLower.includes('vitamin') || qLower.includes('cosmetic')) {
    document.getElementById('subnode-cosmetics').classList.add('active');
  } else {
    document.getElementById('subnode-electronics').classList.add('active');
  }

  nodes.forEach((n, idx) => {
    setTimeout(() => {
      document.querySelectorAll('.tree-node').forEach(el => el.classList.remove('active-node'));
      const el = document.getElementById(n.id);
      if (el) el.classList.add('active-node');
      addLog(n.text, n.cls);
    }, idx * 450);
  });
}

// EDA & Analytics Tab
async function loadEDAData() {
  const cat = document.getElementById('eda-category-select').value;
  try {
    const res = await fetch(`/api/eda?category=${encodeURIComponent(cat)}`);
    const data = await res.json();

    document.getElementById('eda-total-products').textContent = data.total_products;
    document.getElementById('eda-median-price').textContent = formatPrice(data.price_quartiles.median, 'INR');
    document.getElementById('eda-iqr-spread').textContent = formatPrice(Math.round(data.price_quartiles.q3 - data.price_quartiles.q1), 'INR');

    // Decision Donut Chart
    const decisionCtx = document.getElementById('eda-decision-chart').getContext('2d');
    if (edaDecisionChartInstance) edaDecisionChartInstance.destroy();

    const dDist = data.decision_distribution;
    edaDecisionChartInstance = new Chart(decisionCtx, {
      type: 'doughnut',
      data: {
        labels: ['BUY Deals', 'WAIT Period', 'AVOID / Overpriced'],
        datasets: [{
          data: [dDist.BUY || 0, dDist.WAIT || 0, dDist.AVOID || 0],
          backgroundColor: ['#10b981', '#f59e0b', '#f43f5e'],
          borderWidth: 0
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'bottom',
            labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 12 } }
          }
        }
      }
    });

    // Quartiles Bar Chart
    const qCtx = document.getElementById('eda-quartiles-chart').getContext('2d');
    if (edaQuartilesChartInstance) edaQuartilesChartInstance.destroy();

    const q = data.price_quartiles;
    edaQuartilesChartInstance = new Chart(qCtx, {
      type: 'bar',
      data: {
        labels: ['Minimum', '25% (Q1)', 'Median (50%)', '75% (Q3)', 'Maximum'],
        datasets: [{
          label: `Price Spread (${curr})`,
          data: [q.min, q.q1, q.median, q.q3, q.max],
          backgroundColor: 'rgba(6, 182, 212, 0.6)',
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#94a3b8' } }
        },
        scales: {
          x: { ticks: { color: '#64748b' }, grid: { display: false } },
          y: { ticks: { color: '#64748b' }, grid: { color: 'rgba(255,255,255,0.05)' } }
        }
      }
    });

    // Top Buys List
    const topBuysContainer = document.getElementById('eda-top-buys-list');
    topBuysContainer.innerHTML = '';
    data.top_buys.forEach(b => {
      topBuysContainer.innerHTML += `
        <div class="merchant-item" style="cursor:pointer;" onclick="openProductModal('${b.id}')">
          <div>
            <div style="font-weight:600; font-size:13.5px;">${b.name}</div>
            <div style="font-size:11px; color:var(--text-muted);">${b.category}</div>
          </div>
          <div style="text-align:right;">
            <div style="color:var(--buy-green); font-weight:700;">${b.savings_pct}% Under Fair Value</div>
            <div style="font-size:12px; color:#fff;">${formatPrice(b.current_price, b.currency)}</div>
          </div>
        </div>
      `;
    });

    // Top Volatile List
    const topVolatileContainer = document.getElementById('eda-top-volatile-list');
    topVolatileContainer.innerHTML = '';
    data.top_volatile.forEach(v => {
      topVolatileContainer.innerHTML += `
        <div class="merchant-item" style="cursor:pointer;" onclick="openProductModal('${v.id}')">
          <div>
            <div style="font-weight:600; font-size:13.5px;">${v.name}</div>
            <div style="font-size:11px; color:var(--text-muted);">${v.category}</div>
          </div>
          <div style="text-align:right;">
            <div style="color:var(--wait-amber); font-weight:700;">${v.volatility_score}% Volatility</div>
            <div style="font-size:12px; color:#fff;">${formatPrice(v.current_price, v.currency)}</div>
          </div>
        </div>
      `;
    });

  } catch (err) {
    console.error('Failed to load EDA data:', err);
  }
}
