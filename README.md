# CryptoStream

**A real-time data and machine learning platform.** It reads live cryptocurrency trades
from Binance, turns them into 10-second price bars, and predicts whether each price will
be higher 30 seconds later. The whole system runs on one laptop, with free tools.

**Built with:** Python · Redpanda (Kafka) · Spark Structured Streaming · dbt · DuckDB · Dagster ·
LightGBM · MLflow · FastAPI · Streamlit · Docker · GitHub Actions

[![CI](https://github.com/DevammPatel/CryptoStream/actions/workflows/ci.yml/badge.svg)](https://github.com/DevammPatel/CryptoStream/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11-blue) ![license](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="docs/images/dashboard.gif" width="820" alt="The dashboard updating: Bitcoin price, the model's call, its live track record and a candlestick chart">
</p>
<p align="center"><sub>The dashboard on live Binance trades, 26 December 2026. Recorded without Docker: a small script stood in for Redpanda and Spark.</sub></p>

| 2 seconds | 15 minutes | 311 of 311 | 45 and 12 |
|:---:|:---:|:---:|:---:|
| between updates of the live bars | between retrains, with a gate that keeps worse models out | fully received bars match Binance's own data exactly | code tests and data tests |

**Jump to:** [How it works](#how-it-works) · [See it running](#see-it-running) ·
[Where to look, by skill](#where-to-look-by-skill) · [Hard problems](#hard-problems-solved) ·
[Results](#results) · [Quickstart](#quickstart)

---

## How it works

<p align="center">
  <img src="docs/images/architecture.png" width="820" alt="Binance trades flow through Python ingestion, Redpanda and Spark. The batch layer goes through the data lake, dbt and DuckDB, LightGBM and the market summary. The speed layer goes through live bars and FastAPI. Both end at the Streamlit dashboard.">
</p>

One stream of trades takes two paths. The **speed layer** answers now, from bars that are
seconds old. The **batch layer** keeps all the history, checks it, and trains the model.
A 30-second prediction needs the first, and a trustworthy model needs the second.

More detail: [architecture and data contracts](docs/architecture.md) ·
[ingestion](docs/ingestion-notes.md) · [machine learning](ml/README.md) ·
[setup and troubleshooting](docs/development-setup.md) · [roadmap and known limits](docs/roadmap.md)

---

## See it running

<p align="center">
  <img src="docs/images/dagster.png" width="820" alt="Five Dagster assets, all green: compact_lake, lake_to_duckdb, dbt_models, ml_model, market_summary">
</p>
<p align="center"><sub>The batch pipeline in Dagster, after a run on a week of real Binance history. Green means the step succeeded.</sub></p>

<p align="center">
  <img src="docs/images/dashboard-summary.png" width="820" alt="The lower half of the dashboard: a volume chart and a market summary for BTC, ETH and SOL">
</p>
<p align="center"><sub>The lower half of the dashboard: trading volume and the market summary, written here by the built-in template.</sub></p>

<p align="center">
  <img src="docs/images/api.png" width="640" alt="FastAPI documentation listing the health, model, predict, symbols and bars endpoints">
</p>
<p align="center"><sub>The prediction API's own documentation page, at <code>/docs</code>.</sub></p>

**The full Docker stack is tested on every push.** GitHub Actions builds every image, starts
the whole system, and waits for real Binance trades to come out as predictions. This is the
output from 13 November 2026 ([latest runs](https://github.com/DevammPatel/CryptoStream/actions/workflows/ci.yml?query=branch%3Amain)):

```text
ok:   the API answers (5s)
ok:   live bars reach the API (20s)
ok:   backfilled six hours
ok:   the pipeline ran
ok:   a model is served
ok:   a prediction from live bars (269s)
ok:   the live track record is served
ok:   the market summary is saved
ok:   the dashboard answers (0s)
smoke test passed
```

---

## Where to look, by skill

| Skill | What to open |
|---|---|
| **Data engineering** | [`streaming/spark_stream.py`](streaming/spark_stream.py): event-time windows, watermark, deduplication<br>[`orchestration/`](orchestration): Dagster pipeline, lake compaction, history backfill |
| **Analytics engineering** | [`warehouse/`](warehouse): dbt staging, intermediate and mart models, with tests |
| **Data science** | [`ml/train.py`](ml/train.py): purged walk-forward validation, calibration, baselines<br>[`ml/README.md`](ml/README.md): an experiment that didn't make it, and why |
| **Machine learning engineering** | [`ml/api/main.py`](ml/api/main.py): serving, hot reload, fallback<br>[`ml/monitor.py`](ml/monitor.py): scoring live predictions |
| **LLM integration** | [`llm/market_agent.py`](llm/market_agent.py): a prompt limited to given facts, with a template fallback |
| **DevOps** | [`docker-compose.yml`](docker-compose.yml) and [`ci.yml`](.github/workflows/ci.yml): the stack and its end-to-end test |

---

## Hard problems solved

- **Late and repeated trades.** Bars use the time a trade happened, wait 30 seconds for late
  ones, and drop repeated trade IDs. They were compared with Binance's own records:
  [all 311 fully received bars matched](https://github.com/DevammPatel/CryptoStream/pull/1).
- **Scores that look too good.** Each label looks 30 seconds ahead, so training rows that
  overlap the test period are removed. Without that, the model sees part of the answer.
- **Different numbers in training and serving.** Indicators are computed in SQL for training
  and in Python for live bars. A test fails if the two ever disagree.
- **Readers seeing a half-built database.** Each run builds its own copy, tests it, and swaps
  it in with one rename. A failed run changes nothing for users.
- **Spark leaving 7 GB behind.** Exit code 137 showed that Docker was killing Spark. One word,
  `exec`, fixed it: [Spark now stops in a second](https://github.com/DevammPatel/CryptoStream/pull/4)
  and leaves nothing.

---

## Results

<p align="center">
  <img src="docs/images/auc.png" width="820" alt="AUC in five cross-validation folds and the held-out test: 0.539, 0.539, 0.528, 0.542, 0.550 and 0.551, against 0.5 for guessing">
</p>

The model was trained and tested on two separate weeks of real BTC, ETH and SOL bars, about
180,000 rows each. The last 20% of each week was held out:

| Held-out metric | November 2026 | December 2026 |
|---|---|---|
| AUC (guessing is 0.5) | 0.525 | 0.551 |
| Accuracy (always the more common outcome) | 52.7% (52.5%) | 53.9% (52.9%) |
| Brier score, lower is better (always the base rate) | 0.2490 (0.2502) | 0.2473 (0.2492) |

**This is a small edge, not a trading strategy.** It wouldn't cover trading fees, and it
doesn't win every hour. In the recording above, about 1,080 scored calls were right 53.1% of
the time, while always calling the more common side would have scored 54.9%.

<p align="center">
  <img src="docs/images/calibration.png" width="820" alt="Calibration chart: ten groups of predictions lie close to the line of perfect calibration, from 41.6% to 53.9%">
</p>

- Only 45% to 47% of labels are "up", because a move of exactly zero counts as "not up".
- On random made-up prices there is nothing to learn, and the model says so: it stays within
  a few points of 50/50.
- Features from the other coins helped in cross-validation but not on the newest days, so
  they aren't used. The numbers are in [ml/README.md](ml/README.md).

---

## Quickstart

### Option A: offline demo (no Docker, about 2 minutes)

Great for a fast local run, screenshots, or CI. Uses a synthetic-data generator that
produces the exact schema the live pipeline emits.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make seed        # generate realistic synthetic OHLCV bars -> DuckDB + Parquet lake
make dbt         # build dbt models + run data-quality tests
make train       # train LightGBM, log to MLflow, save model
make api         # FastAPI at http://localhost:8000  (docs at /docs)
# in a second terminal:
make dashboard   # Streamlit at http://localhost:8501
```

The local `make` targets read `.env` when it exists, the same way Docker Compose does
(copy `.env.example` to start one).

To use real market history instead of synthetic bars (needs internet, no Docker):

```bash
make backfill-local DAYS=2   # real Binance 10s bars -> data/lake
make refresh                 # Dagster pipeline once: lake -> dbt -> model -> summary
```

### Option B: full live stack (Docker)

Streams **live** Binance trades through the whole pipeline.

```bash
cp .env.example .env
make up           # Redpanda, SeaweedFS, Spark, Dagster, MLflow, API, dashboard, ingestion
make ps           # check services
# Redpanda Console: http://localhost:8085   SeaweedFS files: http://localhost:8888
# MLflow: http://localhost:5001             Dashboard: http://localhost:8501
# Dagster: http://localhost:3000

# Every 15 minutes (REFRESH_CRON in .env) Dagster builds the marts and retrains.
# Early runs fail until there is enough data: the dashboard fills in after the first
# run that finds bars, and predictions start at about 200 rows (15 to 30 minutes).

make backfill     # optional: load 7 days of real history (about 3 minutes) so the
                  # next scheduled run trains on a week of data straight away
```

---

<details>
<summary><b>What each part does</b></summary>

<br>

- **`ingestion/ws_producer.py`**: async Binance WebSocket client with auto-reconnect
  and exponential backoff; normalizes trades and produces to Kafka idempotently.
- **`streaming/spark_stream.py`**: Spark Structured Streaming with event-time
  watermarking; computes 10s OHLCV, VWAP, and order-flow imbalance; writes Parquet to
  the SeaweedFS lake with checkpointing, and publishes bars to Kafka every 2 seconds
  for the live view.
- **`warehouse/`**: dbt project: typed staging view, rolling technical indicators
  (SMA, volatility, relative volume) in `intermediate`, and two marts: a model-ready
  feature matrix with a forward-looking label, and a per-symbol snapshot. Includes
  generic + singular data tests.
- **`ml/train.py`**: LightGBM classifier with walk-forward CV, purged so no training
  label reaches into the test period, and probabilities calibrated on held-out data;
  logs params, metrics against simple baselines, feature importance and the model to MLflow.
  A new model replaces the served one only if it scores at least as well on data
  neither has trained on.
- **`ml/api/main.py`**: FastAPI service that hot-reloads the served model and exposes
  `/predict`, `/predict/{symbol}`, `/symbols`, `/bars/{symbol}`, `/model/info`,
  `/model/live`, `/health`.
- **`ml/monitor.py`**: the live track record: every finished live bar gets a call from
  the served model, settled 30 seconds later, counting only bars newer than its
  training data. Served at `/model/live` and shown on the dashboard.
- **`ml/live.py`**: keeps recent bars from Kafka in memory and computes the same
  indicators as dbt, so predictions use data seconds old, not the 15-minute warehouse.
- **`llm/market_agent.py`**: turns the latest snapshot and the model's call on each
  symbol into a plain-English market read; works offline, upgrades to an LLM narrative
  if a key is set. Dagster saves it after each refresh, and the dashboard only reads
  the saved copy, so the LLM runs once per refresh rather than once per page view.
- **`orchestration/`**: Dagster asset DAG (`compact lake → load → dbt → model →
  summary`) with a 15-minute refresh schedule, plus the Binance history backfill.
- **`dashboard/app.py`**: Streamlit: candlesticks + VWAP, indicators, live model call,
  and the market summary. Refreshes itself every 5 seconds.

</details>

<details>
<summary><b>API example</b></summary>

<br>

```bash
curl -s localhost:8000/predict/btcusdt
# {"prob_up": 0.54, "direction": "up", "confidence": 0.07,
#  "source": "live", "as_of": "2026-01-01T12:00:00+00:00"}

curl -s -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"ret_1":0.0001,"log_ret_1":0.0001,"px_vs_sma30":0.0004,"volatility_30":0.0003,
       "order_flow_imbalance":0.2,"ofi_6":0.1,"rel_volume":1.1,"trade_count":400}'
```

</details>

<details>
<summary><b>Tech stack</b></summary>

<br>

| Layer | Tools |
|---|---|
| Ingestion | Python `asyncio`, `websockets`, `confluent-kafka` |
| Streaming / broker | **Redpanda** (Kafka API), **Spark Structured Streaming** |
| Storage | **SeaweedFS** (S3-compatible) Parquet lake, **DuckDB** serving DB |
| Transformation | **dbt** (staging / intermediate / marts) + data-quality tests |
| ML | **LightGBM**, scikit-learn, walk-forward CV, **MLflow** |
| Serving | **FastAPI**, Pydantic |
| AI | LLM market-summary agent (offline template or OpenAI-compatible) |
| Orchestration | **Dagster** assets + schedule |
| Dashboard | **Streamlit** + Plotly |
| Infra / DevEx | Docker Compose, Makefile, GitHub Actions CI, ruff, pytest |

</details>

---

## Testing & CI

```bash
make test        # pytest: ingestion, data, dbt parity, training and promotion, API,
                 # live track record, summary, dashboard, backfill, compaction
make test-spark  # Spark's bar logic, inside the Spark image (needs `make up` once)
make smoke       # end-to-end check of the running Docker stack
make lint        # ruff
```

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs on every push to main and
every pull request:

- **Lint and tests:** ruff, `dbt build` with its tests, pytest, then the Spark tests
  with PySpark and Java.
- **Docker stack smoke test:** builds every image, starts the stack, and runs
  `scripts/smoke_test.sh`: live Binance trades reach the API, six hours of history are
  backfilled, the Dagster pipeline runs, and the API, summary and dashboard respond.
