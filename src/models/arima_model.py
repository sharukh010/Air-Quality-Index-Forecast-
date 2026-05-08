"""
SARIMA forecaster with automatic fallback to simpler ARIMA when seasonal
fitting is too slow or unstable for the available data length.
"""

from __future__ import annotations

import warnings
from typing import Tuple

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# Candidate orders tried in sequence; first success wins.
_CANDIDATE_CONFIGS: list[Tuple] = [
    ((1, 1, 1), (1, 0, 0, 24)),   # Seasonal AR on daily cycle — fast
    ((1, 1, 1), (0, 1, 0, 24)),   # Seasonal differencing only
    ((2, 1, 2), (0, 0, 0, 0)),    # Non-seasonal ARIMA
    ((1, 1, 0), (0, 0, 0, 0)),    # Simplest fallback
]


class ARIMAForecaster:
    def __init__(self):
        self.result = None
        self.order = None
        self.seasonal_order = None
        self._train: pd.Series | None = None

    def fit(self, train: pd.Series) -> "ARIMAForecaster":
        self._train = train

        for order, seasonal_order in _CANDIDATE_CONFIGS:
            try:
                model = SARIMAX(
                    train,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                result = model.fit(disp=False, maxiter=150)
                self.result = result
                self.order = order
                self.seasonal_order = seasonal_order
                return self
            except Exception:
                continue

        raise RuntimeError(
            "ARIMA fitting failed for all candidate configurations. "
            "Check that the input series has no NaNs and at least 100 observations."
        )

    def forecast(self, steps: int = 48, alpha: float = 0.10) -> pd.DataFrame:
        fc = self.result.get_forecast(steps=steps)
        mean = fc.predicted_mean
        ci = fc.conf_int(alpha=alpha)

        return pd.DataFrame(
            {
                "forecast": mean.values,
                "lower_ci": ci.iloc[:, 0].values,
                "upper_ci": ci.iloc[:, 1].values,
            },
            index=mean.index,
        )

    @property
    def fitted_values(self) -> pd.Series:
        return self.result.fittedvalues

    @property
    def model_summary(self) -> str:
        return (
            f"SARIMA{self.order}x{self.seasonal_order}"
            if self.seasonal_order and self.seasonal_order[-1]
            else f"ARIMA{self.order}"
        )
