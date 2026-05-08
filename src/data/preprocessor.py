from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class DataPreprocessor:
    """Cleans, resamples, scales and sequences PM2.5 time-series data."""

    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._fitted = False

    def clean(self, df: pd.DataFrame, column: str = "pm25") -> pd.Series:
        series = df[column].copy()

        # Collapse duplicate timestamps (multiple sensors → hourly mean)
        if series.index.duplicated().any():
            series = series.groupby(level=0).mean()

        # Enforce hourly frequency
        series = series.resample("h").mean()

        # Fill short gaps (≤ 3 h) by forward propagation, then interpolate
        series = series.ffill(limit=3).interpolate(method="time")

        # Winsorise extreme outliers (outside 1st–99th percentile)
        lo, hi = series.quantile([0.01, 0.99])
        series = series.clip(lo, hi)

        return series.dropna()

    def train_test_split(
        self, series: pd.Series, test_frac: float = 0.20
    ) -> Tuple[pd.Series, pd.Series]:
        cut = int(len(series) * (1 - test_frac))
        return series.iloc[:cut], series.iloc[cut:]

    def scale(self, series: pd.Series) -> np.ndarray:
        values = series.values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(values).flatten()
        self._fitted = True
        return scaled

    def inverse_scale(self, arr: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(arr.reshape(-1, 1)).flatten()

    def make_sequences(
        self, scaled: np.ndarray, seq_len: int = 24
    ) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(scaled) - seq_len):
            X.append(scaled[i : i + seq_len])
            y.append(scaled[i + seq_len])
        return np.array(X), np.array(y)
