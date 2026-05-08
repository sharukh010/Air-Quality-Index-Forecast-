#!/usr/bin/env python
"""
Train a single SARIMA model on the combined PM2.5 data from all 5 cities.

All cities cover the same 2010-2015 period, so their readings are averaged
hour-by-hour into one series. The model learns general pollution patterns
from the full dataset rather than from any single city.

Usage:
    python scripts/train.py           # train on all cities (default)
    python scripts/train.py --days 90
    python scripts/train.py --list-cities
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.local_loader import LocalCSVLoader, LOCAL_CITIES
from src.data.preprocessor import DataPreprocessor
from src.models.arima_model import ARIMAForecaster

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "arima_combined.pkl")


def load_combined(days: int) -> pd.DataFrame:
    """Average PM2.5 across all cities at each timestamp."""
    loader = LocalCSVLoader()
    frames = []
    for city in LOCAL_CITIES:
        df = loader.load(city, last_days=days)
        frames.append(df.rename(columns={"pm25": city}))

    combined = pd.concat(frames, axis=1).mean(axis=1).to_frame("pm25")
    return combined.dropna()


def train(days: int) -> str:
    print(f"  Loading all {len(LOCAL_CITIES)} cities (last {days} days each)...")
    raw = load_combined(days)
    print(f"  Combined series: {len(raw):,} hourly observations")

    pre = DataPreprocessor()
    clean = pre.clean(raw)
    train_data, _ = pre.train_test_split(clean)
    print(f"  Training on {len(train_data):,} observations...")

    t0 = time.time()
    model = ARIMAForecaster()
    model.fit(train_data)
    elapsed = time.time() - t0

    print(f"  Fitted: {model.model_summary}  ({elapsed:.1f}s)")

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"  Saved  -> {MODEL_PATH}")
    return MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a single SARIMA on the combined 5-city PM2.5 dataset.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Days of history to use from each city (default: 90)",
    )
    parser.add_argument(
        "--list-cities",
        action="store_true",
        help="Print the cities included in the combined dataset and exit",
    )
    args = parser.parse_args()

    if args.list_cities:
        print("\nCities included in combined training data:")
        for name in LOCAL_CITIES:
            print(f"  {name}")
        print()
        return

    print(f"\n[train] Combined model  days={args.days}")
    train(args.days)
    print("[train] Done.\n")


if __name__ == "__main__":
    main()
