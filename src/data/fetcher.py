import os
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

# City bounding boxes (west, south, east, north) used to find monitoring stations.
# Only cities with verified active PM2.5 sensors on OpenAQ v3 are listed here.
CITIES = {
    "New Delhi, India":   {"bbox": "76.8,28.4,77.4,28.9"},
    "Mumbai, India":      {"bbox": "72.7,18.9,73.0,19.3"},
    "London, UK":         {"bbox": "-0.5,51.3,0.3,51.7"},
    "New York, USA":      {"bbox": "-74.3,40.5,-73.7,40.9"},
    "Chicago, USA":       {"bbox": "-88.0,41.6,-87.5,42.1"},
    "Seoul, South Korea": {"bbox": "126.7,37.4,127.2,37.7"},
    "Tokyo, Japan":       {"bbox": "139.5,35.5,139.9,35.8"},
}

# Typical PM2.5 base levels (µg/m³) per city for synthetic fallback data
_CITY_PM25_BASE = {
    "New Delhi, India":   120.0,
    "Mumbai, India":       85.0,
    "London, UK":          12.0,
    "New York, USA":       16.0,
    "Chicago, USA":        12.0,
    "Seoul, South Korea":  25.0,
    "Tokyo, Japan":        10.0,
}

_PM25_PARAM_ID = 2    # OpenAQ v3 parameter ID for PM2.5
_ACTIVE_DAYS   = 3    # a station is "active" if it reported within this many days


def _fmt(dt: datetime) -> str:
    """Format a datetime as the Z-suffix string the OpenAQ v3 API expects."""
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class OpenAQFetcher:
    """Fetches PM2.5 measurements from the OpenAQ v3 API.

    Requires a free API key from https://explore.openaq.org/register
    Set it as the environment variable OPENAQ_API_KEY before running.
    """

    BASE_URL = "https://api.openaq.org/v3"

    def __init__(self, api_key: str = ""):
        self.api_key = api_key or os.environ.get("OPENAQ_API_KEY", "")

    @property
    def _headers(self) -> dict:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["X-API-Key"] = self.api_key
        return h

    def has_api_key(self) -> bool:
        return bool(self.api_key)

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _active_locations(self, bbox: str) -> list[dict]:
        """Return locations inside bbox that have PM2.5 and reported recently."""
        cutoff = _fmt(datetime.now(timezone.utc) - timedelta(days=_ACTIVE_DAYS))
        resp = requests.get(
            f"{self.BASE_URL}/locations",
            params={"bbox": bbox, "parameter_id": _PM25_PARAM_ID, "limit": 20},
            headers=self._headers,
            timeout=15,
        )
        resp.raise_for_status()
        return [
            loc for loc in resp.json().get("results", [])
            if (loc.get("datetimeLast") or {}).get("utc", "") >= cutoff
        ]

    def _pm25_sensor_ids(self, location: dict) -> list[int]:
        """Return PM2.5 sensor IDs from a location's sensor list."""
        return [s["id"] for s in location.get("sensors", [])
                if s["parameter"]["id"] == _PM25_PARAM_ID]

    def _fetch_sensor(self, sensor_id: int, date_from: str, date_to: str) -> list[dict]:
        """Fetch measurements for one sensor. Returns [] on any error or no data."""
        try:
            resp = requests.get(
                f"{self.BASE_URL}/sensors/{sensor_id}/measurements",
                params={"datetime_from": date_from, "datetime_to": date_to, "limit": 1000},
                headers=self._headers,
                timeout=30,
            )
            if not resp.ok:
                return []
            records = []
            for m in resp.json().get("results", []):
                val = m.get("value")
                dt  = (m.get("period") or {}).get("datetimeFrom", {}).get("utc")
                if val is not None and val >= 0 and dt:
                    records.append({"datetime": dt, "pm25": float(val)})
            return records
        except Exception:
            return []

    # ── Public API ──────────────────────────────────────────────────────────────

    def fetch(self, city: str, days: int = 60) -> pd.DataFrame | None:
        """Fetch `days` of hourly PM2.5 data for a city. Returns None on failure."""
        if not self.api_key:
            return None

        bbox = CITIES.get(city, {}).get("bbox")
        if not bbox:
            return None

        now       = datetime.now(timezone.utc)
        date_to   = _fmt(now)
        date_from = _fmt(now - timedelta(days=days))

        try:
            locations = self._active_locations(bbox)
            if not locations:
                return None

            records = []
            for loc in locations:
                for sid in self._pm25_sensor_ids(loc):
                    records.extend(self._fetch_sensor(sid, date_from, date_to))

            if not records:
                return None

            df = pd.DataFrame(records)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
            df = df.set_index("datetime").sort_index()
            df = df.resample("h").mean().dropna()
            return df if len(df) >= 24 else None

        except Exception:
            return None


class SyntheticDataGenerator:
    """Generates realistic hourly PM2.5 data with trend, seasonality and noise."""

    def generate(self, city: str, days: int = 90) -> pd.DataFrame:
        base = _CITY_PM25_BASE.get(city, 50.0)
        n = days * 24

        t = np.arange(n)
        date_idx = pd.date_range(end=datetime.now().replace(minute=0, second=0, microsecond=0),
                                 periods=n, freq="h")

        trend  = base * 0.08 * (t / n)
        annual = base * 0.18 * np.sin(2 * np.pi * t / (365 * 24) + 1.5)
        weekly = base * 0.06 * np.sin(2 * np.pi * t / (7 * 24))

        hour  = np.array([d.hour for d in date_idx], dtype=float)
        daily = base * 0.22 * (
            np.exp(-0.5 * ((hour - 8.0) / 1.8) ** 2)
            + np.exp(-0.5 * ((hour - 19.0) / 1.8) ** 2)
        )

        noise_raw = np.random.normal(0, 1, n)
        noise = np.zeros(n)
        noise[0] = noise_raw[0]
        for i in range(1, n):
            noise[i] = 0.72 * noise[i - 1] + noise_raw[i]
        noise *= base * 0.10

        pm25 = base + trend + annual + weekly + daily + noise
        pm25 = np.clip(pm25, 2.0, 500.0)
        return pd.DataFrame({"pm25": pm25}, index=date_idx)
