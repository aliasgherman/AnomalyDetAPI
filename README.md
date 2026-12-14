# AnomalyDetAPI

A standalone timeseries **change-detection and anomaly-detection** service.
Every detector is exposed both as **plain Python functions** (for tests,
notebooks, batch jobs) and as a **FastAPI HTTP service**.

Managed with [uv](https://docs.astral.sh/uv/).

## What it detects

### 1. `seasonal_anomaly` — point anomalies

Seven detectors run on a single KPI timeseries; each returns a flag +
normalized score per timestamp:

| Detector | Idea |
|---|---|
| `hour_baseline` | hour-of-day + weekend MAD z-score vs seasonal median |
| `rolling_hour` | rolling same-hour robust z-score (window=7) |
| `stl` | STL decomposition residual, robust z-score |
| `localoutlierfactor` | LOF on (hour_sin, hour_cos, is_weekend, value) |
| `isolation_forest` | IsolationForest on the same features |
| `holt_winters` | Holt-Winters forecast residual, robust z-score |
| `xgboost` | XGBoost on lag-1/24/168 + calendar features, residual z-score |

A timestamp is reported anomalous only when **all** gates pass:

1. **Vote gate** — at least `max(min_agree, round(vote_threshold × n_active))`
   detectors that actually produced scores agree (defaults: 2 of ~7).
2. **Direction gate** — the move matches the KPI's direction relative to the
   seasonal baseline (`lower_is_better` → spikes only; `higher_is_better` → drops only).
3. **Warmup gate** — the first `warmup_ratio` (default 0.3) of the window is not reported.

### 2. `trend_change` — changepoints via PELT (ruptures)

Detects **changes in a series' trend** using the PELT algorithm from
[ruptures](https://github.com/deberard/ruptures), run on the **seasonal
residual** of the series:

1. A strong hour-of-day + day-of-week median baseline is subtracted, so daily/
   weekly cycles don't produce spurious changepoints (auto-skipped when no
   seasonality is detected).
2. PELT finds the optimal partition of the residual into segments under a
   penalty (`penalty`, higher = fewer changepoints) with `min_size` guard.
3. Each changepoint gets diagnostics: segment means before/after, Δmean,
   direction (`up`/`down`), and a **significance flag** — the shift must exceed
   `significance_z` robust sigmas (estimated from first differences).
4. `res.segments()` returns the trend segments with per-segment slope.

Tuned defaults: `model="rbf"`, `penalty=15`, `min_size=48`.

## Project layout

```
AnomalyDetAPI/
├── pyproject.toml
├── src/anomaly_det_api/
│   ├── core/detectors.py     # seasonal ensemble + DETECTORS registry
│   ├── core/trend_change.py  # PELT changepoint detection (ruptures)
│   ├── functions.py          # plain-function interface (detect_anomalies, detect_trend_changes, ...)
│   ├── schemas.py            # pydantic request/response models (shared envelope)
│   ├── usage.py              # loguru logging + SQLite usage tracker
│   └── api/app.py            # FastAPI app (create_app / app)
├── scripts/download_data.py  # HF dataset downloader + ground truth
└── tests/                    # pytest suite: functions, API, trend unit, datasets
```

## Setup (uv)

```bash
cd AnomalyDetAPI
uv sync --extra dev          # creates .venv, installs deps incl. pytest/httpx
```

## Use as plain functions

### Seasonal anomaly detection

```python
import pandas as pd
from anomaly_det_api.functions import detect_anomalies

df = pd.read_csv("series.csv")  # needs DATETIME_KEY + value column
res = detect_anomalies(df, value_col="kpi", direction="lower_is_better")

print(res.anomalous)            # DataFrame: timestamp, value, baseline, score, vote, detectors
print(res.scores)               # per-detector normalized scores
```

Other entry points:

- `detect_anomalies_from_records(records)` — list of `{timestamp, value}` dicts
- `detect_anomalies_from_csv(path, value_col="kpi")`
- `run_detector("seasonal_anomaly", records)` — dispatch mirroring the API

### Trend-change detection

```python
from anomaly_det_api.functions import detect_trend_changes_from_df

res = detect_trend_changes_from_df(df, value_col="kpi", penalty=15, min_size=48)
for cp in res.significant_changepoints:
    print(cp.timestamp, cp.direction, cp.delta_mean)  # e.g. 2024-03-11 09:10 down -29.6
print(res.segments())   # DataFrame: segment, start, end, n_points, mean_value, slope
```

Also available: `detect_trend_changes_from_records(records)`, and via dispatch
`run_detector("trend_change", records)`.

## Run the API

The server binds to **127.0.0.1:19192** (localhost only) by default:

```bash
export ANOMALYDET_API_TOKEN=my-secret-token   # bearer token for protected endpoints
uv run uvicorn anomaly_det_api.api.app:app --host 127.0.0.1 --port 19192
# or: uv run python -m anomaly_det_api.api.app  (binds 127.0.0.1:19192)
```

Interactive docs at `http://localhost:19192/docs`.

### Authentication

All endpoints except `/health` require a bearer token:

```
Authorization: Bearer <token>
```

The token is read from the `ANOMALYDET_API_TOKEN` environment variable. If it
is not set, a random token is generated at startup and logged once — set the
variable to a fixed value for stable access.

### Usage tracking & metrics

Every request is:

* **logged** via loguru — rotating file sink at `logs/anomaly_det_api.log`
  (10 MB rotation, 5 files kept) plus stderr;
* **recorded in SQLite** (`usage.db`, override with `ANOMALYDET_USAGE_DB`) —
  method, path, status code, client host, authenticated flag and the
  server-side **response time in ms**.

Query the metrics through the API:

```bash
curl -H "Authorization: Bearer $ANOMALYDET_API_TOKEN" \
  http://127.0.0.1:19192/usage/summary
# {"total_requests": 42, "server_errors": 0, "unauthorized_attempts": 2,
#  "by_endpoint": [{"path": "/detect", "n_requests": 10, "avg_ms": 850.2, ...}]}

curl -H "Authorization: Bearer $ANOMALYDET_API_TOKEN" \
  "http://127.0.0.1:19192/usage/recent?limit=20"
```

### Endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | liveness + version (public) |
| GET | `/detectors` | detector types + algorithms 🔒 |
| POST | `/detect` | run detection (body = `DetectionRequest`, `detector_type` selects algorithm) 🔒 |
| POST | `/detect/seasonal` | explicit alias for seasonal anomaly detection 🔒 |
| POST | `/detect/trend_change` | explicit alias for PELT trend-change detection 🔒 |
| GET | `/usage/summary` | request counts, errors, avg/max response time per endpoint 🔒 |
| GET | `/usage/recent` | most recent request events 🔒 |

🔒 = requires `Authorization: Bearer <token>`.

### Example: seasonal anomaly via curl

```bash
curl -X POST http://127.0.0.1:19192/detect \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $ANOMALYDET_API_TOKEN" \
  -d '{
    "series": [
      {"timestamp": "2024-01-01T00:00:00", "value": 100.0},
      {"timestamp": "2024-01-01T01:00:00", "value": 102.5}
    ],
    "kpi": "cpu_usage",
    "detector_type": "seasonal_anomaly",
    "direction": "lower_is_better",
    "detectors": ["hour_baseline", "stl"],
    "vote_threshold": 0.5,
    "warmup_ratio": 0.3
  }'
```

### Example: trend-change via curl

```bash
curl -X POST http://127.0.0.1:19192/detect/trend_change \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $ANOMALYDET_API_TOKEN" \
  -d '{
    "series": [
      {"timestamp": "2024-01-01T00:00:00", "value": 100.0},
      {"timestamp": "2024-01-01T01:00:00", "value": 130.0}
    ],
    "kpi": "cpu_usage",
    "penalty": 15,
    "min_size": 48
  }'
```

### Example: from Python (httpx)

```python
import httpx

TOKEN = "my-secret-token"
headers = {"Authorization": f"Bearer {TOKEN}"}
series = [{"timestamp": ts.isoformat(), "value": float(v)} for ts, v in zip(df.DATETIME_KEY, df.kpi)]

r = httpx.post(
    "http://127.0.0.1:19192/detect",
    json={"series": series, "kpi": "cpu_usage", "detector_type": "seasonal_anomaly"},
    headers=headers,
)
print(r.json()["n_anomalies"], r.json()["anomalies"])

r = httpx.post(
    "http://127.0.0.1:19192/detect/trend_change",
    json={"series": series, "kpi": "cpu_usage"},
    headers=headers,
)
body = r.json()
print(body["n_significant"], body["changepoints"])
```

## Tests

```bash
uv run pytest -v
```

### Dataset evaluation (real data + visual reports)

`tests/test_datasets.py` downloads/uses real timeseries with **known ground-truth
anomalies** from Hugging Face
([pryshlyak/seasonal_time_series_for_anomaly_detection](https://huggingface.co/datasets/pryshlyak/seasonal_time_series_for_anomaly_detection))
and evaluates the seasonal ensemble against them:

```bash
uv run python scripts/download_data.py   # fetch CSVs into data/ (idempotent)
uv run pytest tests/test_datasets.py -v -s
```

For each dataset it computes TP/FP/FN, precision and recall vs. ground truth,
and writes a two-panel figure to `data/plots/`:

* **top panel** — the series, seasonal baseline, ground-truth anomaly windows
  (green), detected anomalies (red dots), **missed anomalies** (orange ×) and
  **false positives** (crimson ×);
* **bottom panel** — per-detector score heatmap around the anomaly window.

A combined `data/plots/report.html` embeds all figures with metrics.

### Trend-change evaluation on datasets

`tests/test_trend_datasets.py` runs the PELT detector on the same downloaded
data and writes `data/plots/trend_*.png` + `trend_report.html`: series with
changepoint lines (red = significant, grey = not), ground-truth windows, and a
residual panel with per-segment means.

```bash
uv run pytest tests/test_trend_datasets.py -v -s
```

## Extending with more detectors

1. **Register the algorithm** — new module under `core/` (like
   `trend_change.py`) or add to the `DETECTORS` registry in `core/detectors.py`.
2. **Extend the schema** — add the type to the `detector_type` Literal in
   `schemas.py` plus any type-specific request fields and a response model.
3. **Add the route** — `POST /detect/<type>` in `api/app.py`, dispatching
   through `functions.run_detector`.

Existing clients and the `/detect` envelope keep working unchanged.