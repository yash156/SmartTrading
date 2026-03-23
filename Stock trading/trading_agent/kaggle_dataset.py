"""
Load NIFTY historical CSV from Kaggle via kagglehub and build multi-timeframe OHLCV.

The dataset ``ashishjangra27/nifty-50-25-yrs-data`` is **daily** OHLC (no volume).
We synthesize ``Volume`` and resample to weekly / month-end bars to stand in for
15m / 1h series in ``ml_engine.build_features`` (same indicator pipeline as live).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "ashishjangra27/nifty-50-25-yrs-data"
DEFAULT_FILE = "data.csv"


def load_nifty_kaggle_dataframe(
    file_path: str = DEFAULT_FILE,
    dataset_slug: str = KAGGLE_DATASET,
) -> pd.DataFrame:
    """
    Load the NIFTY CSV from Kaggle using the pandas adapter.

    Args:
        file_path: File inside the dataset (default ``data.csv``).
        dataset_slug: Kaggle dataset identifier.

    Returns:
        Raw DataFrame with at least ``Date``, ``Open``, ``High``, ``Low``, ``Close``.
    """
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        dataset_slug,
        file_path,
        pandas_kwargs={"parse_dates": ["Date"]},
    )
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame from Kaggle adapter")
    logger.info("Loaded Kaggle dataset %s rows=%s cols=%s", dataset_slug, len(df), list(df.columns))
    return df


def prepare_daily_as_multiframe(
    df: pd.DataFrame,
    synthetic_volume_scale: float = 1e5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Normalize daily OHLC and build three aligned frequency frames for the ML pipeline.

    Maps: daily → ``df_5m`` slot, weekly (Fri) → ``df_15m`` slot, month-end → ``df_1h`` slot.

    Args:
        df: Raw frame with ``Date`` column or DatetimeIndex.
        synthetic_volume_scale: Scale for proxy volume when missing.

    Returns:
        Tuple ``(daily, weekly, monthly)`` OHLCV DataFrames with DatetimeIndex.
    """
    if df is None or df.empty:
        raise ValueError("df is empty")

    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        pass
    elif "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
        out = out.set_index("Date")
    else:
        raise ValueError("DataFrame needs Date column or DatetimeIndex")

    out = out.sort_index()
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(out.columns):
        raise ValueError(f"Missing OHLC columns; have {out.columns.tolist()}")

    ohlcv = out[list(required)].copy()
    if "Volume" in out.columns:
        ohlcv["Volume"] = out["Volume"].astype(float)
    else:
        # Proxy: range-based activity so indicators are well-defined
        ohlcv["Volume"] = (ohlcv["High"] - ohlcv["Low"]).clip(lower=0.01) * synthetic_volume_scale + 1e4

    daily = ohlcv.copy()
    weekly = daily.resample("W-FRI").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    ).dropna(how="any")

    monthly = daily.resample("ME").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    ).dropna(how="any")

    logger.debug("daily=%s weekly=%s monthly=%s", len(daily), len(weekly), len(monthly))
    return daily, weekly, monthly


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raw = load_nifty_kaggle_dataframe()
    d, w, m = prepare_daily_as_multiframe(raw)
    print(d.tail())
    print(w.tail())
    print(m.tail())
