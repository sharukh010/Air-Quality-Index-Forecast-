"""
EPA standard AQI calculation for PM2.5.
Reference: https://www.airnow.gov/sites/default/files/2020-05/aqi-technical-assistance-document-sept2018.pdf
"""

from __future__ import annotations

import pandas as pd

# (C_lo, C_hi, AQI_lo, AQI_hi)  — PM2.5 µg/m³ 24-h average breakpoints
_PM25_BP = [
    (0.0,   12.0,    0,  50),
    (12.1,  35.4,   51, 100),
    (35.5,  55.4,  101, 150),
    (55.5, 150.4,  151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]

# (AQI_lo, AQI_hi, label, hex_colour, health advisory)
AQI_CATEGORIES = [
    (0,   50,  "Good",                          "#00e400",
     "Air quality is satisfactory and poses little or no risk."),
    (51,  100, "Moderate",                       "#ffff00",
     "Acceptable air quality. Unusually sensitive people should limit prolonged outdoor exertion."),
    (101, 150, "Unhealthy for Sensitive Groups", "#ff7e00",
     "Sensitive groups (elderly, children, those with lung/heart conditions) may be affected."),
    (151, 200, "Unhealthy",                      "#ff0000",
     "Everyone may begin to experience health effects. Sensitive groups face serious effects."),
    (201, 300, "Very Unhealthy",                 "#8f3f97",
     "Health alert: everyone may experience serious health effects."),
    (301, 500, "Hazardous",                      "#7e0023",
     "Emergency conditions. Everyone is likely to be affected."),
]


def pm25_to_aqi(concentration: float) -> float:
    c = round(concentration, 1)
    for c_lo, c_hi, aqi_lo, aqi_hi in _PM25_BP:
        if c_lo <= c <= c_hi:
            return round(
                ((aqi_hi - aqi_lo) / (c_hi - c_lo)) * (c - c_lo) + aqi_lo, 1
            )
    return 500.0 if c > 500 else 0.0


def series_to_aqi(series: pd.Series) -> pd.Series:
    return series.apply(pm25_to_aqi)


def get_category(aqi: float) -> dict:
    for lo, hi, label, colour, advice in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return {"label": label, "colour": colour, "advice": advice, "range": (lo, hi)}
    return {
        "label": "Hazardous",
        "colour": "#7e0023",
        "advice": "Emergency conditions. Everyone is likely to be affected.",
        "range": (301, 500),
    }
