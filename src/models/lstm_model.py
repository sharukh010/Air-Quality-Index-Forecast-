"""
Bidirectional LSTM forecaster. TensorFlow/Keras is an optional dependency;
import TF_AVAILABLE to gate usage in the dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import (
        Bidirectional,
        Dense,
        Dropout,
        LSTM,
    )
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    tf.get_logger().setLevel("ERROR")
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class LSTMForecaster:
    """
    Architecture: Bidirectional LSTM (64) → Dropout → LSTM (32) → Dense(16, relu) → Dense(1)
    Input:  scaled PM2.5 array shaped (samples, seq_len, 1)
    Output: single-step predictions rolled into a multi-step forecast
    """

    def __init__(self, seq_len: int = 24):
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is not installed. Run: pip install tensorflow"
            )
        self.seq_len = seq_len
        self.model: Sequential | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build(self) -> Sequential:
        model = Sequential(
            [
                Bidirectional(
                    LSTM(64, return_sequences=True),
                    input_shape=(self.seq_len, 1),
                ),
                Dropout(0.20),
                LSTM(32, return_sequences=False),
                Dropout(0.20),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer=Adam(learning_rate=1e-3), loss="huber")
        return model

    def _make_sequences(self, data: np.ndarray):
        X, y = [], []
        for i in range(len(data) - self.seq_len):
            X.append(data[i : i + self.seq_len])
            y.append(data[i + self.seq_len])
        return np.array(X)[..., np.newaxis], np.array(y)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        scaled_train: np.ndarray,
        epochs: int = 25,
        batch_size: int = 32,
    ) -> "LSTMForecaster":
        X, y = self._make_sequences(scaled_train)

        self.model = self._build()
        self.model.fit(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.10,
            callbacks=[
                EarlyStopping(patience=5, restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(factor=0.5, patience=3, verbose=0),
            ],
            verbose=0,
        )
        return self

    def forecast(self, scaled_data: np.ndarray, steps: int = 48) -> np.ndarray:
        """Autoregressively rolls the last seq_len observations forward `steps` steps."""
        buffer = list(scaled_data[-self.seq_len :])
        preds: list[float] = []

        for _ in range(steps):
            seq = np.array(buffer[-self.seq_len :])[np.newaxis, :, np.newaxis]
            p = float(self.model.predict(seq, verbose=0)[0, 0])
            preds.append(p)
            buffer.append(p)

        return np.array(preds)

    def make_forecast_frame(
        self, raw_preds: np.ndarray, last_timestamp: pd.Timestamp
    ) -> pd.DataFrame:
        idx = pd.date_range(last_timestamp + pd.Timedelta(hours=1),
                            periods=len(raw_preds), freq="h")
        return pd.DataFrame(
            {
                "forecast": raw_preds,
                "lower_ci": raw_preds * 0.84,
                "upper_ci": raw_preds * 1.16,
            },
            index=idx,
        )
