# SmartBuy — AI Multi-Category Market & Price Intelligence System

An end-to-end predictive market intelligence platform that ingests, cleans, analyzes and
forecasts prices across **Electronics**, **Food & Agriculture (Mandi)**, and **Cosmetics**,
returning an actionable **BUY / WAIT / AVOID** recommendation for every product.

Built with **Flask**, **scikit-learn**, **SQLite** and a vanilla-JS dashboard, SmartBuy combines
live e-commerce / government Mandi APIs with non-leaking machine-learning fair-price models to
tell a buyer whether a price is genuinely a good deal.

---

## Problem Statement

Indian retail and wholesale markets suffer from severe price dispersion, volatile supply
cycles, and misleading "discount" labelling:

- The **same electronics product** can differ by thousands of rupees across Amazon.in, Flipkart,
  Croma and Reliance Digital.
- **Agricultural commodities** (onion, potato, tomato, wheat, rice) swing wildly between APMC
  mandis due to harvest seasonality, perishability and daily arrival volumes.
- **Cosmetics & skincare** carry inflated list MRPs with frequent promotional couponing that
  makes it hard to know the true fair value.

Consumers and procurement agents lack a single system that can simultaneously pull live prices,
learn historical fair-value benchmarks, and quantify whether the current asking price is a
bargain, fair, or an overpay.

---

## Objectives

1. Unify three unrelated market verticals (electronics, agricultural mandi, cosmetics) under one
   comparable intelligence platform.
2. Ingest **real live prices** from e-commerce and government open-data APIs with graceful
   offline fallback.
3. Train **non-leaking** regression models that predict an independent *fair price* (not a
   formula re-derivation of the target).
4. Automatically classify a free-text product query into the correct category.
5. Convert model output into a transparent, quantified **BUY / WAIT / AVOID** verdict.
6. Present everything in an interactive, provenance-aware web dashboard (live vs. historical).
7. Provide defensible, academically documented ML metrics (R², MAE, RMSE) validated on held-out
   data.

---

## Key Features

- **Dynamic search with autocomplete** — instant search (keyboard shortcut `/`) with automatic
  ML category classification.
- **Live price ingestion** — queries SerpApi (Google Shopping India), Rainforest / ScraperAPI
  (Amazon.in) and the `data.gov.in` Agmarknet API for real APMC mandi rates.
- **Source provenance badges** — every result is tagged `Live Market Rate` vs
  `Historical Baseline` with a pulsing live indicator.
- **ML fair-price engine** — category-specific regressors predict fair value and a confidence
  band (`fair_price_low` / `fair_price_high`).
- **BUY / WAIT / AVOID decision engine** — fully quantified verdict with a rationale string and
  confidence score.
- **Product dossier modal** — Chart.js price-trend line chart, moving averages, arrival-velocity
  bars and competing merchant quotes.
- **Live refresh** — `POST /api/product/<id>/refresh-live` re-fetches live price, re-predicts the
  fair price, logs a snapshot and redraws the chart.
- **Interactive architecture pipeline visualiser** — animates each stage of the processing
  workflow with streaming logs.
- **EDA hub** — quartile boxplots, decision distributions, savings leaders and volatility
  rankings.
- **Side-by-side comparison** — benchmark up to 4 products feature-by-feature.
- **Graceful offline fallback** — dual-tier fail-safe keeps the app working when APIs are rate
  limited or the network is unavailable.

---

## Technologies Used

| Layer | Technology |
| :--- | :--- |
| Language | Python 3.12 |
| Backend framework | Flask 3.x |
| Data processing | Pandas, NumPy |
| Database | SQLite (`sqlite3`) |
| Machine learning | scikit-learn — Multinomial Naive Bayes, TF-IDF, Gradient Boosting, Random Forest, Ridge |
| Model serialisation | joblib |
| Static chart rendering | Matplotlib |
| Frontend | HTML5, CSS3, vanilla JavaScript, Chart.js 4.4 (CDN), Google Fonts |
| Live data APIs | SerpApi, Rainforest API, ScraperAPI, data.gov.in (Agmarknet OGD India) |
| Tooling | Jupyter Notebook, VS Code config, Windows batch launchers |

Python dependencies are declared in [requirements.txt](requirements.txt):
`flask`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`.

---

## Frontend & Backend Architecture

```
 Browser (index.html + app.js + styles.css + Chart.js)
        │  fetch / JSON
        ▼
 Flask app.py  ── REST API Routes ──────────────────────────────┐
        │                                                        │
        ├── GET  /api/categories            → category stats     │
        ├── GET  /api/search?q=             → classify + search  │
        ├── GET  /api/product/<id>          → dossier + history  │
        ├── POST /api/product/<id>/refresh-live → live refresh    │
        ├── GET  /api/history-26yr/<id>     → 26-year series      │
        ├── GET  /api/compare?ids=          → comparison          │
        └── GET  /api/eda?category=         → EDA aggregates      │
        │                                                        │
        ├──► ml_engine.py        (category classifier + fair-price regression + decision engine)
        ├──► live_price_engine.py (SerpApi / Rainforest / ScraperAPI / data.gov.in + snapshot logging)
        └──► smartbuy.db         (SQLite: products, price_history, price_history_26yr, live_price_snapshots)
```

**Backend (`app.py`)** — a single Flask application exposing the REST endpoints above. It serves
a category classifier prediction, runs the search across the SQLite catalogue, dynamically
synthesises a live record for novel queries, merges historical and live snapshots into a single
time series, and returns a full 10-step pipeline trace.

**ML service (`ml_engine.py`)** — loads the serialised joblib models, predicts the category
(Naive Bayes + TF-IDF), predicts the fair price per category, and produces the
BUY/WAIT/AVOID verdict plus confidence band.

**Live service (`live_price_engine.py`)** — orchestrates the live ingestion chain with strict
timeouts and tiered fallback to cached SQLite baselines, and logs every price tick into
`live_price_snapshots`.

**Frontend (`templates/index.html`, `static/js/app.js`, `static/css/styles.css`)** — a
single-page dashboard using Chart.js for price trends, keyboard-driven search, a dossier modal,
the pipeline-flow simulator and the EDA/compare views.

---

## Database Details (`smartbuy.db`)

SQLite database with four tables:

| Table | Purpose | Key columns |
| :--- | :--- | :--- |
| `products` | Catalogue of analysable products | `id`, `sku`, `name`, `category`, `subcategory`, `brand_or_origin`, `current_price`, `mrp_or_max`, `min_price`, `avg_price`, `fair_price`, `fair_price_low`, `fair_price_high`, `decision`, `decision_score`, `decision_rationale`, `demand_score`, `volatility_score`, `top_merchants_or_markets`, `image_url` |
| `price_history` | Historical price time series per product | `product_id`, `date`, `price`, `volume_or_demand`, `source`, `discount_pct` |
| `price_history_26yr` | 26-year (2001–2026) aggregated series | `product_id`, `year`, `avg_price`, `min_price`, `max_price`, `record_count` |
| `live_price_snapshots` | Real-time ticks logged on every live fetch | `id`, `product_id`, `source_platform`, `live_price`, `mrp`, `fetched_at` |

```sql
CREATE TABLE IF NOT EXISTS live_price_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id      TEXT   NOT NULL,
    source_platform TEXT   NOT NULL,
    live_price      REAL   NOT NULL,
    mrp             REAL,
    fetched_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_snapshots_prod ON live_price_snapshots(product_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_date ON live_price_snapshots(fetched_at);
```

Every search / product view logs a snapshot, so the 2026 price charts grow dynamically during
live demonstrations.

---

## Project Folder Structure

```
SmartBuy/
├── app.py                        # Flask backend + all REST API routes
├── ml_engine.py                  # Category classifier + fair-price regressors + decision engine
├── live_price_engine.py          # Live e-commerce / mandi API ingestion + snapshot logging
├── pipeline_analysis.py          # End-to-end ETL orchestrator
├── prepare_data.py               # Data cleaning & feature engineering
├── train_models_no_leakage.py    # Trains the non-leaking ML models
├── convert_to_inr.py             # INR currency & Indian-merchant normalisation
├── generate_validation_table.py  # Builds the live-vs-predicted validation table
├── test_inr.py                   # Tests: INR normalisation
├── test_live_pipeline.py         # Tests: live ingestion + backend upgrade
├── test_predictions.py           # Tests: ML predictions
├── SmartBuy_Pipeline_Notebook.ipynb  # Interactive pipeline walkthrough
├── requirements.txt              # Python dependencies
├── start_smartbuy.bat            # One-click Windows launcher
├── train_pipeline.bat            # Windows re-training launcher
├── README.md                     # This file
├── PROJECT_REPORT.md             # Full technical report & viva reference
├── .gitignore                    # Git exclusion rules
├── .env.example                  # Template listing required API-key environment variables
├── models/                       # Serialised ML models (joblib)
│   ├── category_classifier_nb.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── electronics_regressor.joblib
│   ├── food_regressor.joblib
│   └── cosmetics_regressor.joblib
├── templates/
│   └── index.html                # Dashboard template
├── static/
│   ├── css/styles.css            # Dashboard styling
│   ├── js/app.js                 # Frontend logic (Chart.js, search, modals)
│   └── images/                   # Category tiles + EDA charts
└── smartbuy.db                   # SQLite database (regenerable via pipeline_analysis.py)
```

> **Datasets are not committed.** The raw source CSVs total ~6.8 GB and exceed GitHub limits.
> See the **Datasets — How to Obtain** section below.

---

## Datasets — How to Obtain

The raw source datasets are **not included in this repository because of their size**. Together
they total roughly **6.8 GB**, and **21 individual files exceed GitHub's 100 MB hard limit**
(several yearly Mandi CSVs are 300–550 MB each). They are ignored via `.gitignore` (`*.csv`) and
must be sourced separately.

To run the full ETL (`pipeline_analysis.py`) from scratch you need the following files placed in
the **project root**:

| Dataset file(s) | Description | Where to obtain |
| :--- | :--- | :--- |
| `2001.csv` … `2026.csv` | 26 years of Indian APMC Mandi daily commodity prices (Agmarknet) | https://agmarknet.gov.in · https://data.gov.in |
| `DatafinitiElectronicsProductsPricingData.csv` | E-commerce electronics pricing data | https://datafiniti.co (Kaggle mirror available) |
| `Cosmetic_products_sales.csv` | Cosmetics & skincare sales / pricing data | https://www.kaggle.com |

Once the CSVs are in place, rebuild the database and retrain the models:

```powershell
python pipeline_analysis.py
```

> **You do not need the datasets to run the application.** The pre-built `smartbuy.db` shipped in
> the repo already contains the processed catalogue, so `python app.py` works immediately.

---

## Installation

### Prerequisites
- Python 3.10+ (developed on 3.12)
- Windows, macOS or Linux

### Steps

```powershell
# 1. Clone the repository
git clone https://github.com/891901/SmartBuy.git
cd SmartBuy

# 2. (Recommended) create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### Optional: Live price APIs (environment variables)

SmartBuy reads **all** live-API keys from environment variables and degrades gracefully (offline
fallback) when they are absent. **Never commit real keys** — the `.env` file is already excluded
by `.gitignore`.

| Variable | Purpose | Required? |
| :--- | :--- | :--- |
| `SERPAPI_API_KEY` | SerpApi Google Shopping (India) | Optional |
| `RAINFOREST_API_KEY` | Rainforest API (Amazon.in) | Optional |
| `SCRAPERAPI_KEY` | ScraperAPI fallback | Optional |
| `DATA_GOV_IN_API_KEY` | data.gov.in Agmarknet Mandi API | Optional (needed for live Mandi rates) |

**1. Create your local `.env` from the template:**

```powershell
Copy-Item .env.example .env      # Windows (PowerShell)
# cp .env.example .env           # macOS / Linux
```

**2. Fill in your keys.** Open `.env` and replace the placeholder values. Only fill in the keys you
actually use. To obtain the **data.gov.in** token: register free at https://data.gov.in, open your
profile → **API key**, and paste it as the value of `DATA_GOV_IN_API_KEY`.

**3. Configure it in your shell** (alternative to the `.env` file):

```powershell
$env:SERPAPI_API_KEY="your-key-here"
$env:DATA_GOV_IN_API_KEY="your-key-here"
```

> **Note on the Mandi API:** if `DATA_GOV_IN_API_KEY` is not set, the live `data.gov.in` Agmarknet
> lookup is skipped and the app automatically falls back to the cached offline Mandi dataset in
> `smartbuy.db`. Every other feature continues to work normally.

---

## How to Run the Project

### Option 1 — One-click Windows launcher
```cmd
start_smartbuy.bat
```
Boots the Flask server and opens **http://127.0.0.1:5000** automatically.

### Option 2 — Command line
```powershell
# (Optional) Rebuild the database & retrain models
python pipeline_analysis.py

# Start the web application
python app.py
```
Then open **http://127.0.0.1:5000**.

### Option 3 — Jupyter Notebook
Open [`SmartBuy_Pipeline_Notebook.ipynb`](SmartBuy_Pipeline_Notebook.ipynb) in VS Code or
Jupyter Lab to inspect each ETL / modelling step interactively.

---

## Machine Learning Models & Performance

> Models were retrained with **strictly independent, non-leaking features** and validated on a
> 20% held-out test split. (Earlier builds reported inflated R² of 1.000 / 0.999 caused by
> target leakage — see `PROJECT_REPORT.md` §9.2.)

| Category | Model | R² | MAE | Primary features |
| :--- | :--- | :--- | :--- | :--- |
| Electronics | Gradient Boosting Regressor | **0.897** | ₹6,121.61 | Brand tier, category benchmark, merchant competition, condition, seasonality |
| Food & Mandi | APMC Mandi Gradient Boosting | **0.805** | ₹790.02 / qtl | Commodity index, state APMC, historical modal rate, arrival supply index, month |
| Cosmetics | Random Forest SKU Regressor | **0.948** | ₹15.64 | SKU code, subcategory, historical rolling price, seasonal month, volume |

**Category classifier:** Multinomial Naive Bayes over a TF-IDF (uni+bi-gram) vectoriser,
~98% accuracy, sub-millisecond inference.

---

## The BUY / WAIT / AVOID Decision Engine

Where `Δ% = (Current Price − Fair Price) / Fair Price × 100`:

- 🟢 **BUY NOW** — Δ% ≤ −3% (or within 2% of the historical channel minimum). Confidence rises
  with the magnitude of the discount.
- 🟡 **WAIT** — −3% < Δ% ≤ 6%, or downward price momentum suggests upcoming markdowns. Fixed
  confidence 75%.
- 🔴 **AVOID / OVERPRICED** — Δ% > 6%; asking price carries an unjustified premium. Confidence
  rises with the premium.

---

## Screenshots

> Replace/add your own captures. The dashboard assets shipped in the repo:

| View | Asset |
| :--- | :--- |
| Electronics category tile | ![Electronics](static/images/cat_electronics.jpg) |
| Food & Mandi category tile | ![Food](static/images/cat_food.jpg) |
| Cosmetics category tile | ![Cosmetics](static/images/cat_cosmetics.jpg) |
| EDA — price distributions | ![EDA distributions](static/images/eda_distributions.png) |
| EDA — decision breakdown | ![Decision breakdown](static/images/eda_decision_breakdown.png) |

**Suggested captures to add manually:** home dashboard, search + autocomplete, product dossier
modal with the Chart.js price trend, the pipeline-flow simulator, and the comparison view.

---

## Future Enhancements

- Add user accounts, saved watchlists and price-drop alerts / email notifications.
- Extend to more verticals (fashion, groceries, pharmacy).
- Time-series forecasting (Prophet / LSTM) for anticipatory price-trend prediction.
- Replace live scraping with official retailer / marketplace partner APIs.
- Containerise with Docker and add CI (linting + tests) via GitHub Actions.
- Add unit/integration test coverage reporting and a `pytest` configuration.
- Migrate SQLite to PostgreSQL for concurrent multi-user deployments.
- Persist ML model versions and metrics with an experiment tracker (MLflow).

---

## Notes

- This project is developed for academic / portfolio purposes.
- **Do not commit API keys or `.env` files** — `.gitignore` already excludes them.
- Raw datasets are intentionally excluded; see the folder-structure note above.

---

## Author

**Saketh Reddy** — GitHub: [@sakethreddy1](https://github.com/sakethreddy1)
