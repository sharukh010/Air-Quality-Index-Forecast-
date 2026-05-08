# AI Prompt: Generate Detailed Project Presentation
# Air Quality Index Forecast Dashboard
#
# HOW TO USE THIS FILE
# ─────────────────────
# Copy everything below the line marked [PROMPT START] and paste it
# into Claude, ChatGPT, Gemini, or any capable AI assistant.
# The AI will produce a full slide-by-slide presentation with speaker notes.
#
# CUSTOMISE BEFORE PASTING:
#   - Change [YOUR NAME] to your actual name
#   - Change [AUDIENCE] to your target (e.g. "university admissions panel",
#     "technical hiring panel", "general audience at a hackathon demo day")
#   - Adjust SLIDE COUNT if you need fewer or more slides
# ─────────────────────────────────────────────────────────────────────────────

# ═══════════════════════ [PROMPT START] ══════════════════════════════════════

You are an expert technical communicator and presentation designer.

Your task is to produce a **complete, detailed slide-by-slide presentation** for the project described below. The presentation will be delivered by [YOUR NAME] to a [AUDIENCE].

---

## OUTPUT FORMAT

For every slide produce exactly this structure:

```
─────────────────────────────────────────────────────
SLIDE [N] — [SLIDE TITLE]
─────────────────────────────────────────────────────
HEADLINE (the single boldest statement on the slide, ≤ 12 words):
  ...

VISUAL / LAYOUT SUGGESTION:
  ...

BULLET POINTS (3–5 concise bullets, each ≤ 20 words):
  • ...
  • ...
  • ...

SPEAKER NOTES (what the presenter says aloud — 150–250 words, conversational,
tells the story behind the bullets, includes transitions to the next slide):
  ...
─────────────────────────────────────────────────────
```

Target total: **14 slides** (including title and closing). Number them 1–14.

Tone: confident, technically honest, story-driven. Show that the builder
understood *why* things were done, not just *what* was done.
Avoid jargon without explanation. Do not use filler phrases like
"In conclusion" or "As you can see."

---

## PROJECT CONTEXT

Below is the complete technical context for the project.
Use it as your authoritative source — do not invent details.

### Project Name
Air Quality Index (AQI) Forecast Dashboard

### One-line Summary
An end-to-end ML pipeline that ingests real PM2.5 pollution sensor data,
trains a time-series forecasting model, and serves 24–168 hour AQI forecasts
through an interactive Streamlit dashboard.

---

### The Problem Being Solved

Air pollution kills approximately 7 million people per year (WHO, 2022).
Most dashboards show the current AQI but do not forecast it.
People with asthma, heart disease, children, or outdoor plans cannot make
informed decisions without knowing what the air quality will be in the
next several hours.

This project adds a forecast dimension: given the last 60–90 days of
hourly PM2.5 readings, predict the next 24–168 hours with a calibrated
confidence interval displayed in a colour-coded, interactive dashboard.

---

### What PM2.5 and AQI Mean (for speaker context)

- **PM2.5**: particles ≤ 2.5 micrometres — penetrate the lungs and
  bloodstream. Measured in µg/m³.
- **AQI**: US EPA 0–500 scale that maps PM2.5 to a public health category.
  Formula: `AQI = ((AQI_Hi - AQI_Lo) / (C_Hi - C_Lo)) × (C_p - C_Lo) + AQI_Lo`
- Categories: Good (0–50), Moderate (51–100),
  Unhealthy for Sensitive Groups (101–150),
  Unhealthy (151–200), Very Unhealthy (201–300), Hazardous (301–500)
- PM2.5 chosen because it is the pollutant most strongly correlated
  with health outcomes and the most widely monitored globally.

---

### Architecture

```
Data Sources                 Processing              Models            UI
─────────────────────        ─────────────────       ─────────────     ─────────────
OpenAQ v3 API  ──────┐       DataPreprocessor        SARIMA            Streamlit
Historical CSV  ─────┼──►    • Dedup                 (primary)    ──►  dashboard
(UCI 2010-2015) ─────┘       • Hourly resample                         (Plotly charts)
Synthetic gen   ─────┘       • Gap-fill              BiLSTM
                             • Winsorise             (optional,
                             • MinMax scale          TensorFlow)
```

Key files:
- `dashboard/app.py`       — Streamlit UI (single-page application)
- `src/data/fetcher.py`    — OpenAQ v3 API client + synthetic generator
- `src/data/local_loader.py` — UCI historical CSV loader
- `src/data/preprocessor.py` — Full cleaning pipeline
- `src/models/arima_model.py` — SARIMA with candidate-config cascade
- `src/models/lstm_model.py`  — Bidirectional LSTM (optional TensorFlow)
- `src/utils/aqi_calculator.py` — EPA AQI formula, 6 category definitions
- `scripts/train.py`         — Offline training on combined 5-city dataset

---

### Data Sources

**1. OpenAQ v3 Live API**
- Originally used v2 (no key needed). Migrated to v3 after v2 deprecation.
- v3 requires a free API key (X-API-Key header).
- City lookup is done via geographic bounding boxes, not city names
  (city-name queries are unreliable in v3's data model).
- Only "active" sensors (reported within last 3 days) are included.
- Returns `None` and triggers fallback if fewer than 24 hourly readings found.

**2. Historical Dataset (UCI ML Repository)**
- 5 Chinese cities: Beijing, Chengdu, Guangzhou, Shanghai, Shenyang
- 2010–2015, hourly readings from multiple monitoring stations per city
- CSV format: separate year/month/day/hour columns (no datetime column)
- Multiple PM_* station columns averaged into one representative pm25 value
- Allows offline demo with 6 years of real data — no API key needed

**3. Synthetic Data Generator**
- Physics-informed fallback when API/CSV unavailable
- Components: city-specific base level + trend + annual seasonality
  + weekly cycle + intraday rush-hour peaks (Gaussian at 08:00 and 19:00)
  + AR(1) noise for temporal correlation
- Each city calibrated to its real-world typical PM2.5:
  Delhi = 120 µg/m³, Tokyo = 10 µg/m³, etc.

---

### Preprocessing Pipeline (DataPreprocessor)

Applied in order before any model sees the data:

1. **Dedup** — Multiple sensors at same timestamp → take hourly mean.
   Reason: Pandas throws on duplicate indices in time-series models.

2. **Resample to hourly** — Enforce strict 1-hour frequency.
   Reason: ARIMA and LSTM both require a regular time grid.

3. **Gap-fill**
   - Forward-fill gaps ≤ 3 hours (sensor briefly offline, last value reasonable)
   - Time-based interpolation for longer gaps (straight line weighted by time)
   - WHY NOT DROP NaN rows: dropping creates irregular index,
     breaks autoregressive lag features.

4. **Winsorise** — Clip outside 1st–99th percentile.
   Reason: Sensor malfunctions produce impossible spikes (e.g., 2000 µg/m³)
   that would dominate the loss function.

5. **MinMax scale [0, 1]** — For LSTM only.
   Reason: Neural networks converge faster on normalised inputs.
   Scaler fit on training data only (no data leakage).

---

### Models

#### SARIMA (default, always available)

SARIMA(p, d, q)(P, D, Q, s), s = 24 (daily cycle)
- AR: today's pollution depends on yesterday's (autoregression)
- I: first-difference removes the upward trend (integration)
- MA: corrects for past forecast errors (moving average)
- S: seasonal terms capture the daily pollution cycle (rush hours etc.)

Implementation detail: Instead of AutoARIMA (slow grid search),
a ranked candidate-config cascade is tried:
```
(1,1,1)(1,0,0,24)  → seasonal AR, best accuracy, tried first
(1,1,1)(0,1,0,24)  → seasonal differencing
(2,1,2)(0,0,0,0)   → non-seasonal fallback
(1,1,0)(0,0,0,0)   → always converges, last resort
```
First config that converges wins.
Returns 90% confidence intervals.

#### Bidirectional LSTM (optional, requires TensorFlow)

Architecture:
```
Input (24, 1) → Bidirectional LSTM (64) → Dropout(0.2)
→ LSTM (32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1)
```
- Trained as one-step predictor; autoregressive rollout for multi-step
- Huber loss (robust to outliers vs MSE)
- EarlyStopping (patience=5) + ReduceLROnPlateau
- TF_AVAILABLE flag gates import; graceful fallback if TF not installed

SARIMA vs LSTM comparison:
| Metric        | SARIMA          | LSTM              |
|---------------|-----------------|-------------------|
| Training time | 2–10 seconds    | 30–120 seconds    |
| Interpretable | Yes             | No (black box)    |
| CI quality    | Formal (stats)  | Heuristic (±16%)  |
| Min data      | ~100 obs        | ~500+ obs         |
| Install size  | statsmodels     | +500 MB TF        |
| Short horizon | Competitive     | Potentially better|

---

### Dashboard Features

- **Sidebar**: city selector, data source radio, historical window slider,
  forecast horizon slider (24–168 h), mini AQI colour guide
- **4 KPI cards**: Current AQI, Air Quality category, Avg Forecast AQI,
  Peak Forecast AQI with expected time
- **Health advisory banner**: colour-coded, EPA-category-specific advice
- **Dual-panel Plotly chart** (shared x-axis):
  - Top: PM2.5 µg/m³ — historical (blue) + forecast (orange) + CI band
  - Bottom: AQI — historical (purple) + forecast (orange/red)
  - "Now" vertical dotted line separating past from forecast
  - AQI category horizontal bands on lower panel
- **AQI distribution bar chart**: hours spent in each category
- **Hour-by-hour forecast table**: PM2.5, AQI, category, upper CI per hour
- **AQI reference expander**: full EPA table
- Dark theme UI (#0b0f19 background, #4fc3f7 historical, #ffa726 forecast)

---

### Bugs Encountered, Diagnosed, and Fixed

These are real problems that occurred during development:

**Bug 1 — OpenAQ v2 API broke silently**
- Symptom: Live data returned nothing, no error raised, always fell to synthetic.
- Root cause: OpenAQ deprecated v2 (Oct 2023). All v2 endpoints return 404.
  The error was swallowed by a broad except block.
- Fix: Migrate to v3 API; add API key handling; add explicit logging;
  add link to registration in the UI warning.
- Learning: External APIs change without warning. Build explicit version
  checks and never rely on broad except to hide API failures.

**Bug 2 — ARIMA failed on short or sparse series**
- Symptom: SARIMAX raised ValueError: "Too few observations" with small windows.
- Root cause: Seasonal ARIMA with s=24 needs ≥2 seasonal periods of data.
  Sparse API responses sometimes returned < 48 clean hourly observations.
- Fix: Candidate config cascade — tries 4 configs from complex to simple,
  first success wins. Simple ARIMA(1,1,0) always converges.
- Learning: Never hard-code a single model config in production.
  Graceful degradation (simpler model) beats crashing.

**Bug 3 — Streamlit cache returned stale model after city change**
- Symptom: Changing city updated the chart data but not the forecast values
  or KPI cards — the old city's model was being reused.
- Root cause: Original code had two cached functions.
  The model-fitting function received a DataFrame as argument.
  Streamlit excludes arguments with a `_` prefix from cache key computation
  (an undocumented performance optimisation).
  Changing the city changed the data but not the cache key for the model.
- Fix: Consolidate data loading and model fitting into one function with
  only primitive hashable args (str, int). No DataFrames cross function boundaries.
- Learning: Streamlit's caching has subtle edge cases. Always use primitive
  types as cache function arguments. Add a visible debug counter when testing.

**Bug 4 — Plotly add_vline raised TypeError on Timestamps**
- Symptom: TypeError on the "now" vertical line when the x-axis was datetime.
- Root cause: Plotly's add_vline() does internal arithmetic on the x value
  to compute axis range. Passing pd.Timestamp causes a type mismatch.
- Fix: Convert timestamp to ISO string; switch to add_shape() which does
  not perform the same internal arithmetic.
- Learning: Plotly handles pandas Timestamps inconsistently across functions.
  Always use ISO strings or Unix floats when passing datetimes to Plotly.

**Bug 5 — Historical CSV had no datetime column**
- Symptom: KeyError: 'datetime' when loading UCI dataset.
- Root cause: The CSV stores time as four separate integer columns:
  year, month, day, hour. No combined datetime column exists.
- Fix: pd.to_datetime(dict(year=df["year"], month=..., day=..., hour=...))
- Learning: Always inspect raw files before writing a loader.
  df.head() and df.dtypes take 10 seconds and save hours.

**Bug 6 — Historical CSV had multiple PM station columns**
- Symptom: KeyError: 'pm25' — no such column in the file.
- Root cause: Each city CSV has multiple columns (PM_Dongsi, PM_Dongsihuan, etc.)
  representing different monitoring stations. No unified pm25 column.
- Fix: Dynamically identify all columns starting with "PM_", average them.
- Learning: Column names are dataset-specific. Parameterise column selection.
  Never hard-code column names without verifying the schema.

**Bug 7 — OpenAQ returning empty results for some cities**
- Symptom: 200 OK with zero locations in results for certain cities.
- Root cause: Bounding boxes were too tight; active-sensor threshold
  (originally 7 days) was too strict for infrequently reporting sensors.
- Fix: Widen bounding boxes; reduce _ACTIVE_DAYS from 7 to 3;
  add minimum data threshold (< 24 observations = treated as failure).
- Learning: A 200 OK with empty results is a failure. Always validate
  response quality, not just HTTP status.

---

### Key Design Decisions

1. **Synthetic fallback**: Not laziness — reliability engineering.
   Dashboard works at any demo, anywhere, without network or API key.

2. **SARIMA as default over LSTM**: SARIMA is 10× faster, interpretable,
   returns formal confidence intervals, needs no GPU or large library.
   For 24–48 hour smooth cyclic forecasts, SARIMA is hard to beat.

3. **Streamlit over Flask/React**: Removes frontend overhead so ML engineering
   is the centrepiece. Re-run-on-interaction is handled by caching.

4. **Plotly over matplotlib**: Interactive charts (hover, zoom, pan) are
   essential for exploring time-series forecasts. Static images are insufficient.

5. **Optional TensorFlow**: TF adds 500 MB to the install and requires
   specific Python/CUDA compatibility. Making it optional means the core
   dashboard works everywhere.

6. **90% CI over 95%**: Narrower band keeps the chart readable without
   sacrificing statistical meaning.

7. **US EPA AQI over WHO**: EPA formula is more widely implemented in software
   and has a direct mapping to public health categories used in most air
   quality apps. WHO thresholds are stricter but less standardised in tooling.

---

### Learnings (summarised)

1. APIs change — design for failure from day one (build fallbacks).
2. Sensor data is dirty by default — preprocessing is the core challenge.
3. ARIMA is more competitive than expected for smooth, seasonal signals.
4. Streamlit caching requires understanding, not just decoration.
5. Graceful degradation (simpler model, synthetic data) > crashing.
6. Build the simplest thing first, make it work, then add complexity.
7. Time-series gaps are not missing data — they are an event. Fill, don't drop.

---

## SLIDE STRUCTURE GUIDE

Use this as a rough skeleton. Adapt if a topic needs more depth:

1.  Title slide
2.  The Problem — why pollution forecasting matters
3.  What PM2.5 and AQI are (from first principles, 30 seconds)
4.  Project overview — what was built
5.  Architecture — the three-layer design
6.  Data Layer — three sources and why three were needed
7.  Preprocessing — why raw sensor data cannot be used directly
8.  Modelling — SARIMA from first principles
9.  Modelling — LSTM and when it adds value
10. Dashboard walkthrough — key features and UX decisions
11. Bugs, Diagnoses, Fixes — the engineering story (pick 3 most interesting)
12. Learnings — what became clear through building
13. What's next — roadmap
14. Closing / Q&A slide

---

## ADDITIONAL INSTRUCTIONS

- For the bugs slide (#11), treat it as the most important technical slide.
  Interviewers and admissions panels remember builders who can debug.
  Show the diagnostic thinking, not just the fix.

- For the modelling slides (#8 and #9), explain SARIMA and LSTM as if
  the audience has heard of machine learning but has not studied time-series.
  Avoid equations on the slides — put the intuition in the bullets and
  the math in the speaker notes for the presenter to decide whether to use.

- For the architecture slide (#5), the visual suggestion should describe
  a clean flowchart from left (data sources) to right (dashboard).

- Speaker notes should feel like natural spoken English, not bullet lists
  read aloud. Include transitions at the end of each set of notes
  (e.g., "Now let's look at how all of this data gets cleaned before
  the model ever sees it.").

- Do NOT invent features, bugs, or data sources that are not listed above.
  Stick strictly to the project context provided.

# ═══════════════════════ [PROMPT END] ════════════════════════════════════════
