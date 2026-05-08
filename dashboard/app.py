"""
AQI Forecast Dashboard — main Streamlit application.
Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data.fetcher import OpenAQFetcher, SyntheticDataGenerator, CITIES
from src.data.local_loader import LocalCSVLoader, LOCAL_CITIES
from src.data.preprocessor import DataPreprocessor
from src.models.arima_model import ARIMAForecaster
from src.utils.aqi_calculator import AQI_CATEGORIES, get_category, pm25_to_aqi, series_to_aqi

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQI Forecast Dashboard",
    page_icon="🌫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f19; }
    section[data-testid="stSidebar"] { background-color: #0d1117; }

    .kpi-card {
        background: linear-gradient(145deg, #131a2b, #1a2540);
        border: 1px solid #1f3155;
        border-radius: 14px;
        padding: 18px 20px 14px;
        text-align: center;
    }
    .kpi-label { font-size: 0.78rem; color: #8ba0bf; letter-spacing: .06em; text-transform: uppercase; }
    .kpi-value { font-size: 2.1rem; font-weight: 700; color: #e8edf5; line-height: 1.15; }
    .kpi-delta { font-size: 0.82rem; color: #5a9cf5; margin-top: 4px; }

    .advisory {
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 6px;
        font-size: 0.88rem;
    }

    .guide-box {
        background: #0d1117;
        border: 1px solid #1f3155;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
        font-size: 0.85rem;
        color: #c0cfe4;
        line-height: 1.7;
    }

    .aqi-chip {
        display: inline-block;
        border-radius: 6px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 2px 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## AQI Forecast")
    st.markdown("---")

    _has_api_key = OpenAQFetcher().has_api_key()

    data_source = st.radio(
        "Data source",
        ["Synthetic (demo)", "Live API — OpenAQ", "Historical Dataset (2010-2015)"],
        index=0,
        help=(
            "Synthetic: demo data shaped after each city's typical pollution levels.\n"
            "Live API: real OpenAQ sensor readings (needs OPENAQ_API_KEY).\n"
            "Historical: real 6-year dataset from 5 Chinese cities (2010-2015)."
        ),
    )

    if data_source == "Live API — OpenAQ" and not _has_api_key:
        st.warning(
            "**No API key found.**  \n"
            "Set `OPENAQ_API_KEY` in your environment.  \n"
            "Get a free key at [explore.openaq.org/register](https://explore.openaq.org/register)",
            icon="🔑",
        )

    if data_source == "Historical Dataset (2010-2015)":
        city = st.selectbox("City", list(LOCAL_CITIES.keys()), index=0)
    else:
        city = st.selectbox("City", list(CITIES.keys()), index=0)

    if data_source == "Live API — OpenAQ":
        days_back = st.slider("Historical window (days)", 60, 180, 90, step=10)
        st.caption("Larger window → more data collected from sensors.")
    elif data_source == "Historical Dataset (2010-2015)":
        days_back = st.slider("Historical window (days)", 30, 90, 60, step=5)
        st.caption("How many days of the archive to use for training.")
    else:
        days_back = st.slider("Historical window (days)", 30, 90, 60, step=5)

    horizon_h = st.slider("Forecast horizon (hours)", 24, 168, 48, step=12)

    st.markdown("---")

    # Mini AQI reference card in sidebar
    st.markdown("**AQI colour guide**")
    for lo, hi, label, colour, _ in AQI_CATEGORIES:
        st.markdown(
            f'<span class="aqi-chip" style="background:{colour}22;'
            f'border:1px solid {colour};color:{colour};">'
            f'{lo}–{hi} {label}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption("Data: [OpenAQ](https://openaq.org) · Historical: UCI ML Repo · AQI: US EPA")


# ── Cached pipeline: load data + fit model ─────────────────────────────────────
# All parameters are plain strings/ints so Streamlit can hash them correctly.
# Keeping everything in one function avoids the `_df` underscore cache-key bug
# where changing the city would reuse the old model.
@st.cache_data(ttl=3_600, show_spinner=False)
def load_and_forecast(
    city: str, source: str, days: int, forecast_h: int
) -> tuple[pd.Series, pd.DataFrame, str]:
    # --- 1. Load raw data ---
    raw_df: pd.DataFrame | None = None
    src_tag = "synthetic"

    if source == "Historical Dataset (2010-2015)":
        try:
            df = LocalCSVLoader().load(city, last_days=days)
            if df is not None and len(df) >= 24:
                raw_df, src_tag = df, "historical"
        except Exception:
            pass

    elif source == "Live API — OpenAQ":
        fetcher = OpenAQFetcher()
        if not fetcher.has_api_key():
            src_tag = "no_key"
        else:
            df = fetcher.fetch(city=city, days=days)
            if df is not None and len(df) >= 24:
                raw_df, src_tag = df, "live"
            else:
                src_tag = "api_failed"

    if raw_df is None:
        raw_df = SyntheticDataGenerator().generate(city=city, days=days)

    # --- 2. Clean & model ---
    pre = DataPreprocessor()
    clean = pre.clean(raw_df)

    model = ARIMAForecaster()
    model.fit(clean)

    forecast_df = model.forecast(steps=forecast_h).clip(lower=0)

    # Pin forecast index to start 1 h after the last observed point
    future_idx = pd.date_range(
        start=clean.index[-1] + pd.Timedelta(hours=1),
        periods=forecast_h,
        freq="h",
    )
    forecast_df.index = future_idx

    return clean, forecast_df, src_tag


# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown("# Air Quality Index Forecast Dashboard")
st.caption(f"PM2.5 measurements and {horizon_h}-hour forecast for **{city}** · Model: SARIMA")

with st.spinner(f"Loading data and fitting model for {city}…"):
    try:
        clean, fc_df, src_tag = load_and_forecast(city, data_source, days_back, horizon_h)
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()

# ── Data-source banners ────────────────────────────────────────────────────────
_src_label = {
    "live":       "Real-time OpenAQ sensor data",
    "historical": "Real historical data (UCI dataset, 2010-2015)",
    "synthetic":  "Synthetic demo data",
    "no_key":     "Synthetic demo data — no API key found",
    "api_failed": "Synthetic demo data — API returned no readings for this city",
}
if src_tag == "historical":
    st.info(f"📊 {_src_label[src_tag]}. Use the *Historical window* slider to change training length.", icon="📊")
elif src_tag == "live":
    st.success(f"✅ {_src_label[src_tag]}.", icon="✅")
elif src_tag in ("no_key", "api_failed"):
    st.warning(f"⚠️ {_src_label[src_tag]}. Switch source in the sidebar for real data.", icon="⚠️")
else:
    st.info(
        f"ℹ️ {_src_label[src_tag]} shaped to match {city}'s typical pollution profile. "
        "Select *Live API* or *Historical Dataset* for real measurements.",
        icon="ℹ️",
    )

# ── Derived metrics ────────────────────────────────────────────────────────────
fc_aqi   = series_to_aqi(fc_df["forecast"])
hist_aqi = series_to_aqi(clean)

cur_pm25  = float(clean.iloc[-1])
cur_aqi   = pm25_to_aqi(cur_pm25)
cat       = get_category(cur_aqi)

prev_pm25 = float(clean.iloc[-25]) if len(clean) > 25 else cur_pm25
delta_aqi = cur_aqi - pm25_to_aqi(prev_pm25)

avg_fc_aqi = float(fc_aqi.mean())
peak_aqi   = float(fc_aqi.max())
peak_time  = fc_aqi.idxmax().strftime("%d %b %H:%M")

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

def _kpi(col, label, value, delta=""):
    col.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>""",
        unsafe_allow_html=True,
    )

_kpi(c1, "Current AQI", f"{cur_aqi:.0f}",
     f"{'▲' if delta_aqi > 0 else '▼'} {abs(delta_aqi):.0f} vs 24 h ago")
_kpi(c2, "Air Quality", cat["label"], f"PM2.5 now: {cur_pm25:.1f} µg/m³")
_kpi(c3, f"Avg Forecast AQI", f"{avg_fc_aqi:.0f}", f"over next {horizon_h} h")
_kpi(c4, "Peak Forecast AQI", f"{peak_aqi:.0f}", f"expected at {peak_time}")

# Health advisory banner
st.markdown(
    f"""<div class="advisory" style="background:{cat['colour']}22;border-left:4px solid {cat['colour']};">
        <strong style="color:{cat['colour']};">Health Advisory — {cat['label']}</strong>
        &nbsp;·&nbsp; {cat['advice']}
    </div>""",
    unsafe_allow_html=True,
)

st.markdown("---")

# ── How to read this dashboard ─────────────────────────────────────────────────
with st.expander("❓ How to read this dashboard", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="guide-box">
            <b>What is PM2.5?</b><br>
            PM2.5 are tiny particles in the air (smaller than 2.5 micrometres) from vehicle exhaust,
            fires, and industry. They can penetrate deep into your lungs and bloodstream.
            The lower the number, the cleaner the air.
            <br><br>
            <b>What is AQI?</b><br>
            The Air Quality Index (AQI) is a 0–500 scale that translates raw PM2.5 readings
            into a simple number anyone can understand. It follows the US EPA standard:
            <br>
            • <b style="color:#00e400;">0–50 Good</b> — air is clean, no precautions needed<br>
            • <b style="color:#cccc00;">51–100 Moderate</b> — acceptable, sensitive people should limit long outdoor activity<br>
            • <b style="color:#ff7e00;">101–150 Unhealthy for Sensitive Groups</b> — children, elderly, asthma sufferers affected<br>
            • <b style="color:#ff0000;">151–200 Unhealthy</b> — everyone may feel effects, wear a mask outdoors<br>
            • <b style="color:#8f3f97;">201–300 Very Unhealthy</b> — health alert, avoid prolonged outdoor activity<br>
            • <b style="color:#e05060;">301–500 Hazardous</b> — emergency conditions, stay indoors
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="guide-box">
            <b>Reading the main chart</b><br>
            The chart has two panels that share the same time axis:<br><br>
            <b>Top panel — PM2.5 (µg/m³)</b><br>
            • <span style="color:#4fc3f7;">━ Blue line</span> — actual PM2.5 measured in the past 72 hours<br>
            • <span style="color:#ffa726;">━ Orange line</span> — what the SARIMA model predicts PM2.5 will be in the future<br>
            • <span style="color:#ffa72655;">░ Shaded band</span> — 90 % confidence interval (the forecast could land anywhere in this range)<br>
            • <span style="color:#aaaaaa;">┅ "Now" line</span> — everything to the LEFT is history; everything to the RIGHT is the forecast<br><br>
            <b>Bottom panel — AQI</b><br>
            Same idea but converted to the 0–500 AQI scale. The coloured horizontal lines show
            the boundaries between AQI categories so you can instantly see how severe the air quality is.<br><br>
            <b>Forecast table</b><br>
            Shows the predicted PM2.5 and AQI hour-by-hour for your chosen forecast horizon.
            The <i>Upper CI</i> column is the worst-case end of the uncertainty range.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ── Main chart ─────────────────────────────────────────────────────────────────
st.subheader("PM2.5 & AQI — Past 72 Hours + Forecast")

CHART_CTX_H = 72
ctx     = clean.iloc[-CHART_CTX_H:] if len(clean) > CHART_CTX_H else clean
ctx_aqi = hist_aqi.iloc[-CHART_CTX_H:] if len(hist_aqi) > CHART_CTX_H else hist_aqi
now_ts  = clean.index[-1]
now_iso = now_ts.isoformat()

fig = make_subplots(
    rows=2, cols=1,
    row_heights=[0.55, 0.45],
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=(
        "PM2.5 Concentration (µg/m³)  —  lower is better",
        "Air Quality Index (AQI)  —  lower is better",
    ),
)

# Historical PM2.5
fig.add_trace(go.Scatter(
    x=ctx.index, y=ctx.values,
    name="Past PM2.5 (measured)",
    line=dict(color="#4fc3f7", width=1.8), opacity=0.9,
    hovertemplate="%{x|%b %d %H:%M}<br><b>PM2.5: %{y:.1f} µg/m³</b><extra>Measured</extra>",
), row=1, col=1)

# Forecast confidence band
fig.add_trace(go.Scatter(
    x=pd.concat([fc_df.index.to_series(), fc_df.index.to_series()[::-1]]),
    y=pd.concat([fc_df["upper_ci"], fc_df["lower_ci"][::-1]]),
    fill="toself",
    fillcolor="rgba(255,167,38,0.20)",
    line=dict(color="rgba(0,0,0,0)"),
    name="90% confidence range",
    hoverinfo="skip",
), row=1, col=1)

# Forecast PM2.5
fig.add_trace(go.Scatter(
    x=fc_df.index, y=fc_df["forecast"],
    name="Forecast PM2.5 (SARIMA)",
    line=dict(color="#ffa726", width=2.8),
    hovertemplate="%{x|%b %d %H:%M}<br><b>Forecast: %{y:.1f} µg/m³</b><extra>Predicted</extra>",
), row=1, col=1)

# Historical AQI
fig.add_trace(go.Scatter(
    x=ctx_aqi.index, y=ctx_aqi.values,
    name="Past AQI (measured)",
    line=dict(color="#7986cb", width=1.8), opacity=0.9,
    hovertemplate="%{x|%b %d %H:%M}<br><b>AQI: %{y:.0f}</b><extra>Measured</extra>",
), row=2, col=1)

# Forecast AQI
fig.add_trace(go.Scatter(
    x=fc_aqi.index, y=fc_aqi.values,
    name="Forecast AQI (SARIMA)",
    line=dict(color="#ff8a65", width=2.8),
    hovertemplate="%{x|%b %d %H:%M}<br><b>Forecast AQI: %{y:.0f}</b><extra>Predicted</extra>",
), row=2, col=1)

# "Now" vertical line (add_shape avoids the pandas Timestamp arithmetic bug in plotly)
for _r in [1, 2]:
    fig.add_shape(
        type="line", xref="x", yref="paper",
        x0=now_iso, x1=now_iso, y0=0, y1=1,
        line=dict(dash="dot", color="#ffffff", width=1.4),
        opacity=0.45, row=_r, col=1,
    )
fig.add_annotation(
    x=now_iso, xref="x", yref="paper", y=1.0,
    text="◀ past  |  forecast ▶",
    showarrow=False,
    font=dict(size=10, color="#8899bb"),
    xanchor="center", yanchor="bottom",
    row=1, col=1,
)

# AQI category bands on lower panel
for lo, hi, label, colour, _ in AQI_CATEGORIES:
    mid = (lo + hi) / 2
    fig.add_hrect(
        y0=lo, y1=min(hi, 350),
        fillcolor=colour, opacity=0.04,
        line_width=0,
        row=2, col=1,
    )
    fig.add_hline(
        y=lo, row=2, col=1,
        line_dash="dot", line_color=colour, line_width=0.8, opacity=0.5,
        annotation_text=label if lo > 0 else "",
        annotation_position="right",
        annotation_font_size=9, annotation_font_color=colour,
    )

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0f19",
    plot_bgcolor="#0d1117",
    height=600,
    margin=dict(t=70, b=20, l=60, r=100),
    legend=dict(
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
        font=dict(size=11),
    ),
    hovermode="x unified",
    font=dict(family="Inter, sans-serif"),
    xaxis=dict(
        range=[ctx.index[0].isoformat(), fc_df.index[-1].isoformat()],
        showgrid=True, gridcolor="#1a2540", gridwidth=1,
        title_text="",
    ),
    xaxis2=dict(
        range=[ctx.index[0].isoformat(), fc_df.index[-1].isoformat()],
        showgrid=True, gridcolor="#1a2540", gridwidth=1,
        title_text="Date / Time",
    ),
)
fig.update_yaxes(showgrid=True, gridcolor="#1a2540", gridwidth=1)
fig.update_yaxes(title_text="PM2.5 (µg/m³)", row=1, col=1)
fig.update_yaxes(title_text="AQI", row=2, col=1)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "**Tip:** Hover over the chart to see exact values. "
    "The shaded orange band shows the uncertainty range — the actual value is likely to fall within it."
)

# ── Bottom row ────────────────────────────────────────────────────────────────
st.markdown("---")
left, right = st.columns([1, 1])

# AQI distribution
with left:
    st.subheader("Historical AQI Distribution")
    st.caption(
        "How many hours in the selected historical period fell into each AQI category. "
        "A tall 'Good' bar means the air was mostly clean during that period."
    )

    buckets = [
        ("Good\n(0–50)",               0,   50,  "#00e400"),
        ("Moderate\n(51–100)",         50,  100, "#cccc00"),
        ("Unhealthy\nSensitive\n(101–150)", 100, 150, "#ff7e00"),
        ("Unhealthy\n(151–200)",       150, 200, "#ff0000"),
        ("Very Unhealthy\n(201–300)",  200, 300, "#8f3f97"),
        ("Hazardous\n(301+)",          300, 9999,"#7e0023"),
    ]
    aqi_vals = hist_aqi.values
    labels  = [b[0] for b in buckets]
    counts  = [int(np.sum((aqi_vals >= b[1]) & (aqi_vals < b[2]))) for b in buckets]
    colours = [b[3] for b in buckets]

    bar_fig = go.Figure(go.Bar(
        x=labels, y=counts,
        marker_color=colours,
        text=counts, textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y} hours<extra></extra>",
    ))
    bar_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f19", plot_bgcolor="#0d1117",
        height=320, margin=dict(t=20, b=10, l=50, r=20),
        yaxis_title="Hours in category",
        yaxis=dict(showgrid=True, gridcolor="#1a2540"),
        showlegend=False,
    )
    st.plotly_chart(bar_fig, use_container_width=True)

# Forecast table
with right:
    st.subheader(f"Hour-by-Hour Forecast — next {horizon_h} h")
    st.caption(
        "Each row is one hour into the future. "
        "*Upper CI* is the pessimistic end of the model's uncertainty range — useful for planning."
    )

    table_df = pd.DataFrame({
        "Date / Time":  fc_df.index.strftime("%b %d  %H:%M"),
        "PM2.5 µg/m³":  fc_df["forecast"].round(1).values,
        "AQI":           fc_aqi.round(0).astype(int).values,
        "Category":      [get_category(a)["label"] for a in fc_aqi.values],
        "Upper CI":      fc_df["upper_ci"].round(1).values,
    })

    _CAT_COLOURS = {
        "Good":                          "#00e400",
        "Moderate":                      "#cccc00",
        "Unhealthy for Sensitive Groups":"#ff7e00",
        "Unhealthy":                     "#ff0000",
        "Very Unhealthy":                "#8f3f97",
        "Hazardous":                     "#7e0023",
    }

    def _colour_category(val: str) -> str:
        c = _CAT_COLOURS.get(val, "")
        return f"color: {c}" if c else ""

    styled = table_df.style.map(_colour_category, subset=["Category"])
    st.dataframe(styled, use_container_width=True, height=320, hide_index=True)

# ── AQI reference table ────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 AQI Category Reference", expanded=False):
    st.caption("US EPA standard — used by this dashboard to colour-code all values.")
    ref_rows = []
    for lo, hi, label, colour, advice in AQI_CATEGORIES:
        ref_rows.append({
            "AQI Range": f"{lo}–{hi}",
            "Category": label,
            "Who is affected": advice,
        })
    ref_df = pd.DataFrame(ref_rows)

    def _colour_label(val: str) -> str:
        c = _CAT_COLOURS.get(val, "")
        return f"color: {c}; font-weight: 600" if c else ""

    st.dataframe(
        ref_df.style.map(_colour_label, subset=["Category"]),
        use_container_width=True,
        hide_index=True,
    )

# ── Footer ────────────────────────────────────────────────────────────────────
from datetime import datetime as _dt
st.markdown("---")
st.caption(
    f"Last refreshed: {_dt.now().strftime('%Y-%m-%d %H:%M')} · "
    f"Source: {_src_label.get(src_tag, src_tag)} · "
    "Model: SARIMA · AQI standard: US EPA"
)
