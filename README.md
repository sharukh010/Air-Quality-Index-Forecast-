# Air Quality Index Forecast Dashboard

> Built by a Grade 10 student who wanted to know if tomorrow's air would be safe to breathe — and ended up rebuilding the whole thing twice along the way.

This README is written from my perspective. Not just what I built, but *how* I thought about it, where I went wrong, and how I fixed it. I think showing the messy middle is more honest than pretending the first version worked.

---

## What I Built

A web dashboard that takes real pollution data, trains a forecasting model on it, and predicts air quality for the next 24–168 hours. The user can pick a city, choose how far ahead they want to forecast, and see whether the air will be safe, moderate, or dangerous.

---

## Why I Built It

I was reading about how air pollution causes millions of deaths every year and thought: most apps just tell you the AQI *right now*. But by the time you check, you're already outside. What if you could see it coming?

That question turned into this project.

---

## How I Approached It — The Honest Story

### Attempt 1 — Train on a dataset, predict any city

My first plan: find a good PM2.5 dataset, train an ARIMA model on it, use that model to predict AQI for any city the user picks.

I found the UCI Beijing PM2.5 dataset — six years of hourly readings from five cities. It looked perfect. I trained the model, the predictions looked reasonable, and I thought I was done.

Then I stopped and actually read the dataset description.

**The data was entirely from China.**

If someone in New York used my dashboard to check tomorrow's air quality, the model would be giving them a prediction shaped by Beijing's pollution patterns — completely different climate, different industry, different geography. The forecast would be meaningless.

I had spent days building something that sounded correct but wasn't. That was a frustrating moment, but it forced me to rethink the whole approach.

---

### Attempt 2 — Fetch real data for the city, train on the fly

Instead of pre-training one model on one dataset, I redesigned the app so that when a user picks a city, it:
1. Fetches recent PM2.5 readings for that specific city from the OpenAQ API
2. Trains the ARIMA model on that city's actual data
3. Uses the freshly trained model to forecast

This way the model always learns from the city it's predicting. A New York forecast is trained on New York's history. A Mumbai forecast is trained on Mumbai's data.

The tradeoff: training takes a few seconds per city switch. I decided that was worth it for accuracy.

---

### Hitting the API Wall

The first API I used (OpenAQ v2) had been deprecated. It was returning 404 errors but the response *looked* like a success — the dashboard was silently falling back to fake data every time, and I didn't notice for two days because the charts still showed up.

I only caught it when I noticed the data looked suspiciously smooth and perfect. I added logging to print what the API was actually returning — and there it was: `{"detail": "Not Found"}` wrapped in a 200 OK.

**Fix:** Migrated to OpenAQ v3. The new version organises sensors by location ID, not city name, so I had to switch to geographic bounding boxes to find sensors:

```python
CITIES = {
    "New Delhi, India": {"bbox": "76.8,28.4,77.4,28.9"},
    "New York, USA":    {"bbox": "-74.3,40.5,-73.7,40.9"},
}
```

I also added a check that flags any sensor that hasn't reported in the last 3 days as inactive — without this, the API was returning sensors with data from years ago.

**What I learned:** A request that doesn't crash is not the same as a request that worked. Always check what you actually received, not just that you received something.

---

### The Data Was a Mess (And I Assumed It Wasn't)

When I loaded the historical CSV as a backup data source, my first line of code was:

```python
df["datetime"]  # KeyError: 'datetime'
```

There was no datetime column. Time was stored as four separate columns: `year`, `month`, `day`, `hour`. I had assumed a format without looking at the file first.

Then after fixing that, I tried `df["pm25"]` — another KeyError. The dataset had no `pm25` column either. It had columns named after individual monitoring stations: `PM_Dongsi`, `PM_US Post`, etc. Multiple sensors per city.

**Fix:**
```python
# Build datetime from parts
df["datetime"] = pd.to_datetime(
    dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"])
)

# Average all station columns into one
pm_cols = [c for c in df.columns if c.startswith("PM_")]
df["pm25"] = df[pm_cols].mean(axis=1)
```

**What I learned:** Open the file before you write the code. `df.head()` would have told me everything in 10 seconds. I spent an hour debugging assumptions I made in 10 seconds.

---

### The Model Crashed on Small Datasets

ARIMA needs enough historical data to learn a seasonal pattern. The daily pollution cycle repeats every 24 hours — so ARIMA needs at least two full cycles (48 data points) before it can model it.

Some cities only had 30 hours of recent sensor data. The model crashed.

**Fix:** I built a fallback cascade — the model tries the most complex config first, and if it fails, automatically tries a simpler one:

```python
_CANDIDATE_CONFIGS = [
    ((1, 1, 1), (1, 0, 0, 24)),   # full seasonal model
    ((1, 1, 1), (0, 1, 0, 24)),   # seasonal differencing only
    ((2, 1, 2), (0, 0, 0, 0)),    # non-seasonal fallback
    ((1, 1, 0), (0, 0, 0, 0)),    # always converges
]
```

It always finds *something* that fits, even on short data.

---

### The Dashboard Showed Stale Results After City Change

When I switched cities in the sidebar, the chart updated — but the summary cards (current AQI, forecast peak, health advisory) kept showing the old city's values.

I confirmed the data was refreshing by printing it inline. The data was correct. The model was the problem.

The bug was in how I was using Streamlit's cache. I had split the work across two cached functions — one fetched data, one received that data and ran the model. I had named the data parameter `_df` (with a leading underscore) as a style convention. What I didn't know: Streamlit *intentionally* skips underscore-prefixed arguments when building cache keys. My model was being cached on city name only — it never saw that the data changed.

**Fix:** Combined everything into one function with only simple `str` and `int` arguments. No DataFrames crossing cache boundaries.

**What I learned:** When you use a framework feature you haven't fully read the docs for, don't assume you understand it. I read the caching documentation *after* the bug. I should have read it before.

---

### Thinking About Users Who Aren't Me

Somewhere during testing I thought: *what if someone with no background in air quality uses this?*

I knew what PM2.5 meant, what ARIMA was doing, what an AQI of 152 implied for someone with asthma. A random user would see a number and a chart and have no idea what to do with it.

So I added guides inside the dashboard:

- **AQI explainer** — what the 0–500 scale means, broken down by health category with colour coding
- **Health advisory banner** — tells you specifically what the forecast means: *"AQI forecast to reach 'Unhealthy' on Tuesday. Sensitive groups should avoid prolonged outdoor activity."*
- **PM2.5 explainer** — what particulate matter is, why 2.5 microns matters, why PM2.5 is more dangerous than PM10

I hadn't planned any of this. It came from actually imagining someone else using the tool — not just myself.

---

### Building a Fallback for When Everything Else Fails

After getting burned by the API, I built a synthetic data generator as a last resort. If the live API is down and no historical data is loaded, the dashboard generates realistic-looking PM2.5 series from scratch:

```
PM2.5(t) = base_level
          + annual trend (worse in winter)
          + weekly cycle (lower on weekends)
          + daily pattern (morning/evening rush peaks)
          + random noise
```

Each city has a calibrated baseline — synthetic Delhi starts at 120 µg/m³, synthetic Tokyo at 10 µg/m³. It's not real data, but it's realistic enough to demo the forecast functionality.

I built this late. I should have built it first. A working demo that uses synthetic data is infinitely more useful than a broken demo that needs a live API.

---

## How I Used AI

I used Claude throughout this project — but not to write the code for me.

I used it to understand things I didn't know yet. When ARIMA kept crashing, I described what was happening and asked why a time-series model would need a minimum number of data points. The explanation helped me understand the *math* behind the bug, not just the fix. That's when I came up with the cascade approach myself.

When the Streamlit cache wasn't working, I described the symptom and asked what could cause cached functions to return stale values even when the input seemed to change. Claude pointed me toward how `@st.cache_data` builds its cache key — I hadn't read that part of the docs. From there I found the underscore convention issue myself.

The pattern: I described what I observed, asked *why* it might be happening, and then went back to the code with a better mental model. I tried not to ask "fix this for me" — I asked "help me understand this."

That approach meant I actually learned from every bug instead of just patching it.

---

## Tools and Stack

| Tool | What I used it for |
|------|-------------------|
| Python | Everything |
| Streamlit | Interactive web dashboard |
| ARIMA (statsmodels) | Time-series forecasting model |
| Plotly | Charts |
| OpenAQ v3 API | Live PM2.5 sensor data |
| UCI PM2.5 Dataset | Offline historical backup data |
| pandas | Data loading, cleaning, resampling |
| Claude (AI) | Understanding bugs, learning concepts |

---

## Getting Started

```bash
git clone <repo-url>
cd aqi-forecast-dashboard
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The dashboard opens at `http://localhost:8501`.

**No API key?** That's fine. Select **Historical Dataset** in the sidebar — it works completely offline using the included UCI data.

**Want live data?** Get a free OpenAQ key at [explore.openaq.org/register](https://explore.openaq.org/register) and add it to a `.env` file:
```
OPENAQ_API_KEY=your_key_here
```

---

## What I'd Do Differently

1. **Look at the data before writing the loader.** Two bugs (wrong column names, split datetime) would have been caught in 30 seconds with `df.head()`.
2. **Build the fallback first.** The synthetic generator was the last thing I added. It should have been the first.
3. **Read the framework docs before using the feature.** The Streamlit caching bug cost me a full day because I assumed I understood what `@st.cache_data` did.
4. **Question your dataset's relevance early.** The China-vs-USA problem was obvious in hindsight. I should have asked "is this data appropriate for this use case?" before training anything.

---

## Data Sources

- **Live data:** [OpenAQ v3 API](https://api.openaq.org)
- **Historical data:** [UCI ML Repository — Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data)
- **AQI standard:** [US EPA AQI Technical Assistance Document](https://www.airnow.gov/sites/default/files/2020-05/aqi-technical-assistance-document-sept2018.pdf)

---

MIT License
