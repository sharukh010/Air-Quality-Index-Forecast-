# Air Quality Index Forecast Dashboard

An end-to-end machine-learning pipeline that ingests real PM2.5 pollution data, trains a time-series forecasting model, and serves interactive AQI forecasts through a Streamlit dashboard.

This document is written as a learning journal. Every technical decision is explained, every bug that was hit is documented, and every fix is traced back to the root cause. The goal is to show not just what was built, but how thinking evolved along the way.

---

## Table of Contents

1. [What Problem Is Being Solved](#1-what-problem-is-being-solved)
2. [What is PM2.5 and AQI — From First Principles](#2-what-is-pm25-and-aqi--from-first-principles)
3. [Project Architecture](#3-project-architecture)
4. [Data Layer — Where the Data Comes From](#4-data-layer--where-the-data-comes-from)
5. [Preprocessing — Why Raw Sensor Data Cannot Be Used Directly](#5-preprocessing--why-raw-sensor-data-cannot-be-used-directly)
6. [Modelling — Why SARIMA and Why LSTM](#6-modelling--why-sarima-and-why-lstm)
7. [Dashboard Design Decisions](#7-dashboard-design-decisions)
8. [Bugs Hit, Root Causes, and Fixes](#8-bugs-hit-root-causes-and-fixes)
9. [Learnings and Takeaways](#9-learnings-and-takeaways)
10. [Getting Started](#10-getting-started)
11. [Project Roadmap](#11-project-roadmap)

---

## 1. What Problem Is Being Solved

Air pollution kills approximately 7 million people per year globally (WHO, 2022). The risk is not evenly distributed — it spikes unpredictably based on weather, traffic, industrial output, and season. People with asthma, heart disease, or young children cannot make informed daily decisions (go outside? wear a mask? keep windows closed?) without knowing what the air quality will be in the next several hours.

Most pollution dashboards show you where the AQI is *right now*. This project adds a forecast dimension: given the last 60–90 days of PM2.5 readings, predict the next 24–168 hours with a calibrated uncertainty band.

**Why build it from scratch instead of using an existing app?**

Because the goal is not just the working product — it is understanding every layer: how the data is collected, why it is noisy, how time-series models work, and what happens when you deploy them in an interactive UI. Building it yourself forces every abstraction to become concrete.

---

## 2. What is PM2.5 and AQI — From First Principles

### PM2.5

"PM2.5" means "particulate matter with a diameter of 2.5 micrometres or less." To put that in perspective, a human hair is roughly 60–70 micrometres wide. These particles are too small to be filtered by your nose and upper airways — they go straight into your lungs and can enter your bloodstream.

Sources include:
- Vehicle exhaust (especially diesel)
- Coal and wood burning
- Industrial emissions
- Wildfires
- Secondary formation (gas-phase precursors like SO₂ and NOₓ reacting in the atmosphere)

PM2.5 is measured in micrograms per cubic metre of air (µg/m³). A reading of 10 µg/m³ is considered safe by WHO guidelines. Cities like Delhi and Beijing routinely exceed 150 µg/m³ in winter.

### Why PM2.5 Specifically?

There are many air pollutants: PM10, NO₂, O₃, CO, SO₂. PM2.5 is chosen because:
1. It is the pollutant most strongly correlated with health outcomes in epidemiological studies.
2. It is the most widely monitored — almost every air quality network measures it.
3. The US EPA AQI formula maps PM2.5 directly to health risk categories, giving it immediate interpretability.

### AQI

The Air Quality Index is a scale (0–500) that translates a raw PM2.5 concentration into a public health message. The US EPA designed it so that non-scientists can instantly understand the risk.

The translation uses a piecewise linear interpolation between breakpoints:

```
AQI = ((AQI_Hi - AQI_Lo) / (C_Hi - C_Lo)) × (C_p - C_Lo) + AQI_Lo
```

Where `C_p` is the measured PM2.5 concentration and the Hi/Lo values are the standard EPA breakpoints:

| PM2.5 (µg/m³) | AQI Range | Category                     | Who is at Risk                           |
|---------------|-----------|------------------------------|------------------------------------------|
| 0.0 – 12.0    | 0–50      | Good                         | Nobody                                   |
| 12.1 – 35.4   | 51–100    | Moderate                     | Unusually sensitive individuals          |
| 35.5 – 55.4   | 101–150   | Unhealthy for Sensitive Groups | Children, elderly, those with lung/heart disease |
| 55.5 – 150.4  | 151–200   | Unhealthy                    | Everyone begins to feel effects          |
| 150.5 – 250.4 | 201–300   | Very Unhealthy               | Health alert for everyone                |
| 250.5+        | 301–500   | Hazardous                    | Emergency conditions                     |

The formula is implemented verbatim from the [EPA technical document](https://www.airnow.gov/sites/default/files/2020-05/aqi-technical-assistance-document-sept2018.pdf) in `src/utils/aqi_calculator.py`.

---

## 3. Project Architecture

```
aqi-forecast-dashboard/
│
├── dashboard/
│   └── app.py                ← Streamlit UI — the entry point for users
│
├── src/
│   ├── data/
│   │   ├── fetcher.py        ← OpenAQ v3 API client + synthetic data generator
│   │   ├── local_loader.py   ← Historical CSV loader (UCI dataset, 2010-2015)
│   │   └── preprocessor.py   ← Cleaning, resampling, scaling, sequencing
│   │
│   ├── models/
│   │   ├── arima_model.py    ← SARIMA forecaster (statsmodels)
│   │   └── lstm_model.py     ← Bidirectional LSTM (TensorFlow/Keras, optional)
│   │
│   └── utils/
│       └── aqi_calculator.py ← US EPA AQI formula and category definitions
│
├── scripts/
│   └── train.py              ← Offline training script (combines all 5 cities)
│
├── data/
│   ├── raw/                  ← Source CSV files and cached API responses
│   └── processed/            ← Cleaned output (auto-generated, git-ignored)
│
├── models/                   ← Saved model artefacts (.pkl files, git-ignored)
├── .env                      ← OPENAQ_API_KEY (never committed)
├── requirements.txt
├── Makefile
└── README.md
```

**Why this layout?**

The project separates concerns into three clear layers:
- **Data layer** (`src/data/`): knows how to acquire and clean data, knows nothing about models or UI.
- **Model layer** (`src/models/`): knows how to fit and forecast, knows nothing about data sources or UI.
- **Presentation layer** (`dashboard/`): wires everything together and handles user interaction.

This means you can swap the model (ARIMA → LSTM → Prophet) without touching the data layer, and you can change the data source (API → CSV → database) without touching the model layer.

---

## 4. Data Layer — Where the Data Comes From

There are three data modes, selected at runtime from the sidebar.

### 4a. Live API — OpenAQ

[OpenAQ](https://openaq.org) is an open-source platform that aggregates real-time air quality measurements from government and community sensors worldwide.

**Original plan:** Use the OpenAQ v2 API, which was public and required no authentication.

**What happened:** OpenAQ deprecated v2 in 2023 and launched v3. The v3 API requires a free registration and an API key sent in request headers. Code written against v2 broke silently — the old endpoints started returning 404 or 403. This is documented in the [Bugs section](#8-bugs-hit-root-causes-and-fixes).

**Current implementation (v3):**

Rather than querying by city name (unreliable in v3's data model), the fetcher uses geographic bounding boxes. Each city is defined by its lat/lon bounding box, and the API is queried to find all active PM2.5 monitoring stations within that box.

```python
CITIES = {
    "New Delhi, India":   {"bbox": "76.8,28.4,77.4,28.9"},
    "Mumbai, India":      {"bbox": "72.7,18.9,73.0,19.3"},
    ...
}
```

A station is considered "active" only if it reported data within the last 3 days (`_ACTIVE_DAYS = 3`). Stale stations are skipped — otherwise you get sparse, years-old data.

For each active station, individual sensor measurements are fetched and merged into a single hourly PM2.5 series (multiple sensors at one location are averaged).

If the API returns fewer than 24 hourly observations for a city, the result is treated as a failure and the synthetic fallback is used.

### 4b. Historical Dataset (UCI, 2010-2015)

Five Chinese cities (Beijing, Chengdu, Guangzhou, Shanghai, Shenyang) each have six years of hourly PM2.5 readings from multiple monitoring stations. This is real measured data from government sensors, downloaded from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data).

**Why include this?**

The OpenAQ API requires a key and depends on network connectivity. The historical dataset gives users a way to explore real data offline, without any API key. It also enables longer-horizon analysis — 6 years of data reveals annual seasonality that 90 days of live data cannot.

**Challenge:** The CSV format is non-standard. There is no single datetime column — instead there are separate `year`, `month`, `day`, and `hour` integer columns. There are also multiple PM monitoring station columns per file (e.g., `PM_Dongsi`, `PM_Dongsihuan`, `PM_Nongzhanguan`).

`LocalCSVLoader` handles both of these: it reconstructs a datetime index using `pd.to_datetime(dict(year=..., month=..., day=..., hour=...))` and averages all columns that start with `PM_`.

### 4c. Synthetic Data Generator

When neither the API nor historical data is available (or for demos), a physics-informed synthetic generator creates realistic-looking PM2.5 time series.

"Realistic" means more than random noise. Real PM2.5 data has identifiable structure:

```
PM2.5(t) = base_level
          + long-term trend (pollution increasing over years)
          + annual seasonality (worse in winter for Northern cities)
          + weekly cycle (lower on weekends, less traffic)
          + intraday pattern (morning rush ~08:00, evening rush ~19:00)
          + AR(1) noise (today's pollution is correlated with yesterday's)
```

Each city has its own `base_level` calibrated to its real-world typical PM2.5:

```python
_CITY_PM25_BASE = {
    "New Delhi, India":   120.0,   # one of the most polluted cities
    "Tokyo, Japan":        10.0,   # among the cleanest
    ...
}
```

This means the synthetic Delhi data looks like Delhi, not like London.

**Why not just use zeros or constants?**

A model trained on flat data would learn nothing and produce flat forecasts. The synthetic generator ensures the model sees enough variation to make meaningful predictions, even in demo mode.

---

## 5. Preprocessing — Why Raw Sensor Data Cannot Be Used Directly

`DataPreprocessor` in `src/data/preprocessor.py` applies five steps before any model sees the data.

### Step 1 — Deduplicate (collapse multiple sensors)

When multiple sensors report at the same timestamp (e.g., two monitoring stations in the same city), a naive read would produce duplicate timestamps. Pandas throws errors when time-series models see non-monotonic or duplicated indices.

Fix: Group by timestamp and take the mean.

```python
if series.index.duplicated().any():
    series = series.groupby(level=0).mean()
```

### Step 2 — Resample to hourly

Real sensor data is not always perfectly hourly. Some sensors report every 30 minutes, some every 2 hours, some irregularly. ARIMA and LSTM both require a regular time grid.

Fix: Resample to `"h"` (hourly) using `.resample("h").mean()`. This bins any sub-hourly readings into their hour and averages them.

### Step 3 — Gap-fill

Even after resampling, gaps exist. Sensors go offline. Communication fails. A 2-hour gap is innocuous — the air quality probably changed little. A 48-hour gap is more concerning and should be treated differently.

Strategy:
- Forward-fill gaps of 3 hours or fewer (`ffill(limit=3)`). If the sensor was off for an hour, the last known reading is a reasonable approximation.
- For longer gaps, use time-based interpolation (`interpolate(method="time")`). This draws a straight line between the last known and next known reading, weighted by elapsed time.

**Why not just drop the NaN rows?**

Dropping gaps creates an irregular index, which breaks `.resample()` and makes autoregressive models produce incorrect lag features. Filling is always better for time-series than dropping.

### Step 4 — Winsorise (clip outliers)

Sensor malfunctions can produce spikes like 2000 µg/m³ (physically impossible in most locations). These outliers would dominate the model's loss function and skew forecasts.

Fix: Clip values outside the 1st–99th percentile of the observed distribution. This is city-specific — a 300 µg/m³ reading is an outlier for London but plausible for Delhi.

### Step 5 — Scale (for LSTM only)

Neural networks are sensitive to input magnitude. ARIMA works on the raw values, but LSTM converges much faster when inputs are in [0, 1].

MinMax scaling: `x_scaled = (x - x_min) / (x_max - x_min)`

Crucially, the scaler is fit on the training data and then applied to the forecast inputs. The predictions are then inverse-scaled back to µg/m³ before display.

If you scale the test data using test statistics, you're leaking future information into your model. The scaler must only see training data.

---

## 6. Modelling — Why SARIMA and Why LSTM

### SARIMA (Seasonal AutoRegressive Integrated Moving Average)

SARIMA is a classical statistical model for time series. Understanding it from scratch:

**AR (AutoRegressive):** The current value is a linear function of past values. PM2.5 today depends on PM2.5 yesterday.

**I (Integrated):** The data is differenced to make it stationary (constant mean and variance over time). Air pollution trends upward over years, so one differencing removes the trend.

**MA (Moving Average):** The current value depends on past forecast errors. If the model consistently under-predicted last hour, it corrects.

**S (Seasonal):** A second set of AR/I/MA terms that operate at a seasonal lag. For hourly pollution data, the natural period is `s=24` — pollution follows a daily cycle. Monday at 08:00 looks like Tuesday at 08:00.

The notation `SARIMA(p, d, q)(P, D, Q, s)` captures all of this. A reasonable default for hourly pollution is `(1,1,1)(1,0,0,24)`.

**Why not use AutoARIMA (automatic parameter selection)?**

AutoARIMA from the `pmdarima` library runs a grid search over hundreds of parameter combinations. For a dashboard where the model is refit on every user interaction, this would take minutes. Instead, a ranked list of 4 candidate configurations is tried in order, and the first that converges is used:

```python
_CANDIDATE_CONFIGS = [
    ((1, 1, 1), (1, 0, 0, 24)),   # seasonal AR, fast
    ((1, 1, 1), (0, 1, 0, 24)),   # seasonal differencing
    ((2, 1, 2), (0, 0, 0, 0)),    # non-seasonal ARIMA
    ((1, 1, 0), (0, 0, 0, 0)),    # simplest fallback
]
```

The list is ordered from most to least complex. The first config captures the daily seasonal cycle. If it fails (e.g., too little data for two full seasonal periods), the next config is tried. The final fallback always converges because it has no seasonal component.

**What SARIMA returns:** A mean forecast plus a confidence interval. The 90% CI is used — this means the model expects the actual value to fall within the shaded band 90% of the time, assuming its statistical assumptions hold.

### Bidirectional LSTM

An LSTM (Long Short-Term Memory) is a type of recurrent neural network designed to learn from sequential data. Standard RNNs "forget" long-range patterns because gradients shrink as they propagate backwards in time. LSTMs solve this with a memory cell that can hold information across many timesteps.

**Bidirectional:** The input sequence is read forwards and backwards simultaneously. For pollution forecasting, this means the model can learn patterns like "a spike at 19:00 is typically preceded by rising readings from 17:00" — temporal context from both directions.

Architecture used:

```
Input: (batch, 24, 1)             ← last 24 hourly PM2.5 readings
  ↓
Bidirectional LSTM (64 units, return_sequences=True)
  ↓
Dropout (20%)                     ← prevents overfitting
  ↓
LSTM (32 units)
  ↓
Dropout (20%)
  ↓
Dense (16, ReLU)
  ↓
Dense (1)                         ← next hour's PM2.5
```

**Why Huber loss instead of MSE?**

Mean Squared Error penalises large errors quadratically. A single bad sensor reading (outlier) can dominate the loss and corrupt training. Huber loss is quadratic for small errors but linear for large errors — it is robust to outliers without ignoring them entirely.

**Autoregressive rollout for multi-step forecasting:**

The LSTM is trained as a one-step-ahead predictor. To forecast 48 hours ahead, it is rolled out autoregressively: each prediction becomes the next input, and the window is slid forward one step.

This accumulates error — each step depends on the previous prediction, which itself may be wrong. This is an inherent limitation of single-step training for multi-step forecasting. The uncertainty band for LSTM is therefore approximated (±16% of the predicted value) rather than computed from a formal statistical distribution.

**Why is LSTM optional?**

TensorFlow adds approximately 500 MB to the installation and requires specific Python/CUDA compatibility. A dashboard that fails to start because TF is not installed is worse than a dashboard with only ARIMA. The code gates TF behind a try/except at import time:

```python
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
```

### Why SARIMA is the default

| Criterion            | SARIMA                         | LSTM                          |
|----------------------|--------------------------------|-------------------------------|
| Training time        | 2–10 seconds                   | 30–120 seconds                |
| Interpretability     | Full (inspect AR/MA terms)     | Black box                     |
| Uncertainty          | Formal statistical CI          | Heuristic approximation       |
| Minimum data needed  | ~100 observations              | ~500+ for meaningful training |
| Dependencies         | `statsmodels` only             | TensorFlow (~500 MB)          |
| Accuracy (short horizon) | Competitive                | Potentially better            |

For a 24–48 hour forecast of a smooth, cyclic signal like hourly pollution, SARIMA is hard to beat in practice. It captures the daily cycle explicitly through its seasonal terms. LSTM shines when the patterns are more complex and nonlinear, and when enough training data exists to learn them.

---

## 7. Dashboard Design Decisions

### Why Streamlit?

Streamlit lets you build an interactive ML dashboard in pure Python — no HTML, CSS, or JavaScript. For a portfolio project where the ML engineering is the centrepiece, Streamlit removes frontend overhead so the data science can speak for itself.

The downside: Streamlit re-runs the entire script on every user interaction. This is why `@st.cache_data` is essential — without it, the ARIMA model would be refit on every slider movement.

### The Caching Strategy

```python
@st.cache_data(ttl=3_600, show_spinner=False)
def load_and_forecast(city: str, source: str, days: int, forecast_h: int) -> ...:
```

`@st.cache_data` memoises the function by hashing all its arguments. The TTL of 3600 seconds (one hour) means live API data is refreshed hourly — frequently enough to stay current, infrequently enough not to hammer the API.

**Critical constraint:** All arguments must be hashable. Passing a DataFrame or list as an argument causes Streamlit to either raise an error or (worse) silently use a stale cached result. Every argument to `load_and_forecast` is a plain `str` or `int`.

### Why Plotly Instead of Matplotlib?

Matplotlib produces static images. Plotly produces interactive charts — hover to see exact values, zoom in on the forecast, pan the time axis. For time-series data with a dense forecast table, interactivity is not a luxury; it is necessary for users to actually read the chart.

### Dark Theme

Air quality dashboards are often used at night (checking tomorrow morning's pollution before a commute). A dark theme reduces eye strain and looks cleaner on portfolio presentations.

### The Synthetic Data Generator as a Demo Safety Net

If someone demos this project and has no API key and no internet connection, the dashboard still works. The synthetic data captures the essential character of each city's pollution profile, so the model, charts, and health advisories all behave realistically. A demo that crashes is worse than a demo on simulated data.

---

## 8. Bugs Hit, Root Causes, and Fixes

This section documents every significant problem encountered during development. The fix is less important than the diagnosis — understanding why something breaks is the actual learning.

---

### Bug 1 — OpenAQ v2 API Broke Silently

**Symptom:** The live data fetch returned no results. No error was raised. The dashboard silently fell back to synthetic data every time.

**Investigation:**
- Added explicit logging to the fetch function.
- Discovered the API was returning `{"detail": "Not Found"}` with a 404 status code.
- Checked the OpenAQ website: v2 was deprecated in October 2023. All v2 endpoints redirect or return 404.

**Root cause:** OpenAQ migrated from v2 (`api.openaq.org/v2`) to v3 (`api.openaq.org/v3`). The v3 API has a fundamentally different data model: sensor readings are now organised by sensor ID, not by location name. City-name queries no longer work.

**Fix:**
1. Updated the base URL to `https://api.openaq.org/v3`.
2. Replaced city-name queries with bounding-box queries to find monitoring stations within a geographic area.
3. Added API key requirement — v3 requires a free registration. The key is read from the `OPENAQ_API_KEY` environment variable.
4. Added `has_api_key()` check; the UI shows a clear warning and a link to register if the key is missing.

**Learning:** External APIs change. Do not depend on an undocumented API endpoint staying stable. Always check the official changelog before debugging — the symptom (no data) was identical to "city has no sensors," which wasted time before the API version change was noticed.

---

### Bug 2 — ARIMA Failed to Fit on Short Series

**Symptom:** With a small `days_back` slider value (30 days, 720 hours), SARIMA with seasonal order `(1, 0, 0, 24)` raised a `ValueError: Too few observations`.

**Root cause:** A seasonal ARIMA with period `s=24` needs at least 2 full seasonal periods of data to estimate the seasonal AR coefficient — that is, at least 48 observations. With 30 days of data, this is easily satisfied. But the issue was a different edge case: when a city's API returned sparse data (not every hour was covered), the cleaned series after gap-fill could be much shorter than expected. One city returned 3 days of data; `seasonal_order=(1, 0, 0, 24)` needs those 3 days to actually cover 48+ distinct hours.

**Fix:** Implemented a candidate config cascade. Rather than a single hard-coded SARIMA order, the model tries a ranked list from most to least complex. If the seasonal model fails (for any reason — not enough data, numerical instability, convergence failure), it falls back to a simpler config automatically.

```python
_CANDIDATE_CONFIGS = [
    ((1, 1, 1), (1, 0, 0, 24)),   # first choice
    ((1, 1, 1), (0, 1, 0, 24)),   # second choice
    ((2, 1, 2), (0, 0, 0, 0)),    # non-seasonal fallback
    ((1, 1, 0), (0, 0, 0, 0)),    # always converges
]
```

**Learning:** When building systems that must not crash, always have a fallback. Graceful degradation (simpler model) is better than an exception. The user gets a forecast — even if it is less accurate — rather than an error screen.

---

### Bug 3 — Streamlit Cache Returned Stale Model When City Changed

**Symptom:** Changing the city in the sidebar appeared to update the chart, but the health advisory, KPI cards, and forecast values did not change — they showed the previous city's data.

**Investigation:**
- Added `st.write(clean.describe())` to confirm the data was being re-loaded correctly. It was.
- The data was fresh, but the *model* was producing the previous city's forecast.
- Discovered the original code had two separate cached functions: one for data loading (returning a DataFrame) and one for model fitting (receiving the DataFrame as an argument).

**Root cause:** Streamlit's `@st.cache_data` hashes all function arguments to generate a cache key. When a DataFrame is passed as an argument, Streamlit hashes its contents. If two cities happen to produce DataFrames with the same hash (unlikely but possible with synthetic data sharing the same random seed), the cache returns the wrong result. More critically, the original function used the `_df` naming convention (Streamlit excludes arguments with a leading underscore from the cache key as a performance optimisation). This meant the model was cached only on the city name, not on the actual data — so a re-fetch with the same city name returned the old model.

**Fix:** Consolidated data loading and model fitting into a single function with only primitive hashable arguments (`str`, `int`). The function is responsible for both steps internally, so there is no DataFrame being passed between cached functions.

**Learning:** Streamlit's caching has subtle conventions (the `_` prefix exclusion) that are easy to misread. When debugging caching issues, add a visible counter or timestamp to confirm the function is actually being called fresh. Never pass DataFrames between cached Streamlit functions.

---

### Bug 4 — Plotly `add_vline` Raised TypeError on Timestamps

**Symptom:** The "now" vertical line (separating historical data from forecast) raised `TypeError: unsupported operand type(s) for -: 'Timestamp' and 'float'` when using `fig.add_vline(x=now_timestamp)`.

**Root cause:** Plotly's `add_vline` function internally does arithmetic on the `x` value to compute axis range adjustments. When the x-axis is a datetime axis, Plotly expects either a raw Unix timestamp (integer) or an ISO string. Passing a `pd.Timestamp` object directly triggers a type error in Plotly's internal calculation.

**Fix:** Convert the timestamp to an ISO 8601 string before passing it to Plotly. Switch from `add_vline()` to `add_shape()` (which does not perform the same internal arithmetic):

```python
now_iso = clean.index[-1].isoformat()

fig.add_shape(
    type="line", xref="x", yref="paper",
    x0=now_iso, x1=now_iso, y0=0, y1=1,
    line=dict(dash="dot", color="#ffffff", width=1.4),
)
```

**Learning:** Plotly has inconsistent handling of pandas datetime types across its different drawing functions. When passing timestamps to Plotly, always use ISO strings or Unix floats. Never trust that a `pd.Timestamp` will be handled the same way as a `datetime` or a string.

---

### Bug 5 — Historical CSV Had No Single Datetime Column

**Symptom:** When loading the UCI dataset CSVs, `pd.to_datetime(df["datetime"])` raised `KeyError: 'datetime'`.

**Root cause:** The UCI PM2.5 dataset stores time as four separate integer columns: `year`, `month`, `day`, `hour`. There is no `datetime` column in the file.

**Fix:** Reconstruct the datetime from the component columns using `pd.to_datetime`'s dictionary interface:

```python
df["datetime"] = pd.to_datetime(
    dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"])
)
```

This is an underdocumented but very useful feature of pandas: `pd.to_datetime` accepts a dict of Series, each containing one datetime component.

**Learning:** Real-world datasets almost never have a clean, ready-to-use datetime column. Always inspect the raw file before writing the loader. `df.head()` and `df.dtypes` take 10 seconds and save hours.

---

### Bug 6 — Historical CSV Had Multiple PM Monitoring Station Columns

**Symptom:** After fixing the datetime issue, `df["pm25"]` raised `KeyError: 'pm25'`.

**Root cause:** The UCI dataset files do not have a column named `pm25`. Instead, they have multiple columns named after individual monitoring stations within the city: `PM_Dongsi`, `PM_Dongsihuan`, `PM_Nongzhanguan`, `PM_US Post` (for Beijing). Each column represents a different physical sensor at a different location in the city.

**Fix:** Dynamically identify all columns that start with `PM_` and average them into a single representative value:

```python
pm_cols = [c for c in df.columns if c.startswith("PM_")]
df["pm25"] = df[pm_cols].astype(float).mean(axis=1)
```

**Why average instead of picking one?** A single station may be poorly sited (near a highway, in a park) and not representative of city-wide air quality. Averaging multiple stations produces a more robust estimate of the city's overall pollution level.

**Learning:** Never assume you know the column names of a dataset before opening it. Always write exploratory code first (`df.columns`, `df.dtypes`, `df.head()`). Only then write the production loader.

---

### Bug 7 — OpenAQ API Returning Empty Results for Some Cities

**Symptom:** For certain cities (e.g., Tokyo), the API returned a successful 200 response but with zero matching locations in the `results` array.

**Root cause:** Two separate issues:
1. The bounding box for some cities was too tight and missed nearby sensors.
2. The `_ACTIVE_DAYS` threshold (originally set to 7 days) was filtering out sensors that were technically active but had not reported very recently.

**Fix:**
- Adjusted bounding boxes to be slightly larger for cities where sensor density is lower.
- Reduced `_ACTIVE_DAYS` from 7 to 3 — a sensor that reported within 3 days is considered active.
- Added a minimum threshold: if fewer than 24 hourly observations are retrieved, the result is treated as a failure and the synthetic fallback is used. This prevents the model from training on 2 observations.

**Learning:** When integrating with external data sources, always validate the response quality, not just the HTTP status. A 200 OK with zero results is a failure. Write explicit checks and log them.

---

## 9. Learnings and Takeaways

These are the non-obvious things that became clear only after hitting the problems above.

**1. APIs change without notice — design for failure from day one.**
The OpenAQ v2 → v3 migration was announced, but only if you were subscribed to their mailing list. The correct response is to build in graceful fallbacks (synthetic data) so the system degrades usefully rather than breaking completely.

**2. Sensor data is dirty by default.**
Every assumption you make about data quality will be violated: timestamps are duplicated, gaps appear at inconvenient hours, outliers cluster around sensor calibration events, and column names are non-standard. The preprocessing pipeline is not boilerplate — it is the core engineering challenge.

**3. ARIMA is more competitive than it looks.**
Before building the LSTM, SARIMA was expected to be a simple baseline that the neural network would obviously beat. In practice, for 24–48 hour forecasts of a smooth, seasonal signal, SARIMA is fast, interpretable, and accurate. LSTM is genuinely useful when patterns are highly nonlinear or when the forecast horizon is very long.

**4. Caching in Streamlit requires understanding, not just decoration.**
Slapping `@st.cache_data` on every function does not guarantee correct behaviour. The cache key is built from function arguments — pass complex objects and the key computation becomes unpredictable. Keep cached function signatures to primitive types only.

**5. Graceful fallbacks are not laziness — they are reliability engineering.**
The synthetic data generator started as a "quick fix" for demos. It turned out to be what makes the project actually useful as a portfolio piece — anyone can run it, anywhere, without an API key or an internet connection, and it will demonstrate the full pipeline with realistic data.

**6. Build the simplest thing first, make it work, then add complexity.**
The project started with ARIMA on synthetic data. That worked in an afternoon. Each subsequent addition (live API, historical CSV, dark theme, LSTM) was built on top of a stable foundation. Trying to build all of it at once would have made debugging much harder.

**7. Time-series gaps are not missing data — they are an event.**
A 6-hour gap in PM2.5 readings is information: the sensor was down. Dropping rows creates an irregular index and breaks autoregressive models. Filling gaps (with appropriate assumptions) is not just a data cleaning step — it is a modelling decision.

---

## 10. Getting Started

### Prerequisites

- Python 3.11 or higher
- (Optional) TensorFlow 2.15+ for the LSTM model

### 1 — Clone and install

```bash
git clone <repo-url>
cd aqi-forecast-dashboard

# Install core dependencies (ARIMA dashboard only)
pip install -r requirements.txt

# Optional: add LSTM support
pip install tensorflow>=2.15.0
```

Or use Make:

```bash
make install
```

### 2 — (Optional) Add your OpenAQ API key

Create a `.env` file in the project root:

```
OPENAQ_API_KEY=your_key_here
```

Get a free key at [explore.openaq.org/register](https://explore.openaq.org/register). Without it, the dashboard uses synthetic data or the historical CSV dataset.

### 3 — Launch the dashboard

```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

Or:

```bash
make run
```

### 4 — Explore with real historical data

No API key required. In the sidebar:
1. Select **Historical Dataset (2010-2015)** as the data source.
2. Choose any of the five Chinese cities.
3. Adjust the historical window and forecast horizon.

### Makefile commands

| Command          | Description                                              |
|------------------|----------------------------------------------------------|
| `make install`   | Install all Python dependencies                          |
| `make run`       | Launch dashboard at localhost:8501                       |
| `make run-dev`   | Launch with hot-reload on file save                      |
| `make fetch`     | Smoke-test OpenAQ API for all configured cities          |
| `make train`     | Train a combined SARIMA on all 5 historical cities       |
| `make lint`      | Check code style with flake8                             |
| `make format`    | Auto-format with black                                   |
| `make clean`     | Remove Python cache and generated artefacts              |

---

## 11. Project Roadmap

### Done
- [x] Synthetic data generator with city-specific profiles
- [x] OpenAQ v3 API client with bbox-based sensor discovery
- [x] Historical CSV loader for UCI 2010-2015 dataset
- [x] Full preprocessing pipeline (dedup, resample, gap-fill, winsorise, scale)
- [x] SARIMA forecaster with candidate config cascade
- [x] Bidirectional LSTM forecaster (implemented, TF optional)
- [x] Streamlit dashboard: KPI cards, dual-panel chart, AQI distribution, forecast table
- [x] Health advisory banner with EPA category colours
- [x] Dark theme UI

### In Progress
- [ ] Wire LSTM into the dashboard as a selectable model (sidebar radio button)
- [ ] Show active model name (SARIMA vs BiLSTM) in chart title and footer

### Future
- [ ] Add Prophet as a third model option (captures holidays and irregular seasonality)
- [ ] Add WHO AQI standard alongside US EPA
- [ ] City comparison mode (plot two cities side by side)
- [ ] Export forecast as CSV
- [ ] Automated daily refresh via cron / scheduled re-train

---

## Data Sources and Standards

- **Live data:** [OpenAQ v3 API](https://api.openaq.org) — community air quality network
- **Historical data:** [UCI ML Repository — Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) (Liang, X. et al.)
- **AQI standard:** [US EPA AQI Technical Assistance Document](https://www.airnow.gov/sites/default/files/2020-05/aqi-technical-assistance-document-sept2018.pdf)
- **PM2.5 health effects:** [WHO Global Air Quality Guidelines, 2021](https://www.who.int/publications/i/item/9789240034228)

---

## License

MIT — free to use, adapt, and cite in academic or professional work.
