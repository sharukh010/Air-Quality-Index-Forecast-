import os
import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_THIS_DIR, "..", "..", "data", "raw")

LOCAL_CITIES = {
    "Beijing (2010-2015)": "BeijingPM20100101_20151231.csv",
    "Chengdu (2010-2015)": "ChengduPM20100101_20151231.csv",
    "Guangzhou (2010-2015)": "GuangzhouPM20100101_20151231.csv",
    "Shanghai (2010-2015)": "ShanghaiPM20100101_20151231.csv",
    "Shenyang (2010-2015)": "ShenyangPM20100101_20151231.csv",
}


class LocalCSVLoader:
    """Loads historical PM2.5 data from local CSV files (Chinese cities, 2010-2015).

    Each CSV has year/month/day/hour columns plus multiple PM_* station columns.
    All available PM readings are averaged into a single 'pm25' series.
    """

    def __init__(self, data_dir: str | None = None):
        self.data_dir = os.path.abspath(data_dir or _DATA_DIR)

    def load(self, city: str, last_days: int | None = None) -> pd.DataFrame:
        filename = LOCAL_CITIES.get(city)
        if filename is None:
            raise ValueError(
                f"Unknown city: {city!r}. Available cities: {list(LOCAL_CITIES)}"
            )

        path = os.path.join(self.data_dir, filename)
        df = pd.read_csv(path, na_values=["NA", ""])

        # Build a proper DatetimeIndex from the component columns
        df["datetime"] = pd.to_datetime(
            dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"])
        )
        df = df.set_index("datetime").sort_index()

        # Average all PM measurement station columns
        pm_cols = [c for c in df.columns if c.startswith("PM_")]
        df["pm25"] = df[pm_cols].astype(float).mean(axis=1)

        result = df[["pm25"]].dropna(how="all")

        if last_days is not None:
            cutoff = result.index[-1] - pd.Timedelta(days=last_days)
            result = result[result.index >= cutoff]

        return result
