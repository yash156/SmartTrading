"""
XGBoost signal classifier: feature engineering, labelling, training, inference.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytz
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight

import indicators
from kaggle_dataset import load_nifty_kaggle_dataframe, prepare_daily_as_multiframe

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

_MODEL_PATH_DEFAULT = Path(__file__).resolve().parent / "model.joblib"


def _create_classifier() -> Any:
    """
    Prefer XGBoost; fall back to sklearn HGB when libomp / native lib is missing (common on macOS).

    Returns:
        An unfitted classifier with ``fit``, ``predict``, ``predict_proba``, and ``classes_``.
    """
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
        )
    except Exception as e:
        logger.warning(
            "XGBoost unavailable (%s); using HistGradientBoostingClassifier instead",
            e,
        )
        return HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=0.0,
            random_state=42,
        )


def _ts_utc_naive(idx: pd.DatetimeIndex | pd.Index) -> pd.Series:
    """
    Convert index to timezone-naive UTC datetime64 for merge_asof alignment.

    Using timezone-naive UTC avoids pandas timezone-comparison bugs that silently
    produce all-NaN merges when mixing tz-aware DatetimeArrays across DataFrames.
    All yfinance data arrives in UTC so this is a no-op strip, not a conversion.
    """
    dti = pd.DatetimeIndex(idx)
    if dti.tz is not None:
        dti = dti.tz_convert("UTC").tz_localize(None)
    return pd.Series(dti, index=idx)


def _oi_encode(sig: str) -> int:
    if sig == "bullish":
        return 1
    if sig == "bearish":
        return -1
    return 0


def build_features(
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    options_metrics: dict[str, Any] | None,
) -> pd.DataFrame:
    """
    Merge multi-timeframe indicators and options metrics into model features.

    Args:
        df_5m: 5m OHLCV with indicators from ``add_all_indicators``.
        df_15m: 15m with indicators.
        df_1h: 1h with indicators.
        options_metrics: Parsed options dict or ``None`` (uses neutral defaults).

    Returns:
        Feature matrix indexed like ``df_5m`` after ``merge_asof`` alignment.
    """
    if df_5m is None or df_5m.empty:
        raise ValueError("df_5m is empty")
    for d, name in ((df_15m, "15m"), (df_1h, "1h")):
        if d is None or d.empty:
            raise ValueError(f"{name} is empty")

    # options_metrics must be real data — no hardcoded fallbacks.
    # If caller passes None the options features are simply excluded (NaN → dropna).
    om = options_metrics  # may be None; handled per-feature below

    left = df_5m.copy().sort_index()
    left["_ts"] = _ts_utc_naive(left.index).values
    left = left.sort_values("_ts")

    r15 = df_15m.copy().sort_index()
    r15["_ts"] = _ts_utc_naive(r15.index).values
    r15 = r15.rename(
        columns={
            "rsi": "rsi_15m",
            "ema_ribbon_score": "ribbon_15m",
            "supertrend_direction": "st_15m",
        },
    )[["rsi_15m", "ribbon_15m", "st_15m", "_ts"]]
    r15 = r15.sort_values("_ts")

    r1h = df_1h.copy().sort_index()
    r1h["_ts"] = _ts_utc_naive(r1h.index).values
    r1h["price_vs_ema50_1h"] = (r1h["Close"] - r1h["ema_50"]) / r1h["ema_50"].replace(0, np.nan)
    r1h = r1h.rename(
        columns={
            "rsi": "rsi_1h",
            "ema_ribbon_score": "ribbon_1h",
        },
    )[["rsi_1h", "ribbon_1h", "price_vs_ema50_1h", "_ts"]]
    r1h = r1h.sort_values("_ts")

    m = pd.merge_asof(left, r15, on="_ts", direction="backward")
    m = pd.merge_asof(m, r1h, on="_ts", direction="backward")
    m.index = left.index

    feats = pd.DataFrame(index=m.index)

    # --- Price-derived features (always real) ---
    feats["rsi"] = m["rsi"]
    feats["supertrend_direction"] = m["supertrend_direction"]
    feats["ema_ribbon_score"] = m["ema_ribbon_score"]
    feats["atr_pct"] = m["atr"] / m["Close"].replace(0, np.nan) * 100.0
    feats["rsi_bull_div"] = m["rsi_bull_div"].astype(float)
    feats["rsi_bear_div"] = m["rsi_bear_div"].astype(float)
    # VWAP: real when volume > 0, proxy (rolling typical price) otherwise.
    # Either way it is computed from actual price bars — not a hardcoded number.
    feats["vwap_dist_pct"] = (m["Close"] - m["vwap"]) / m["vwap"].replace(0, np.nan) * 100.0

    # --- Multi-timeframe features (always real) ---
    feats["rsi_15m"] = m["rsi_15m"]
    feats["ribbon_15m"] = m["ribbon_15m"]
    feats["st_15m"] = m["st_15m"]
    feats["rsi_1h"] = m["rsi_1h"]
    feats["ribbon_1h"] = m["ribbon_1h"]
    feats["price_vs_ema50_1h"] = m["price_vs_ema50_1h"]

    # --- Options/market features (real when available, absent otherwise) ---
    # These are only populated when the caller provides verified live market data.
    # No hardcoded fallback — if om is None, these stay NaN and are dropped by dropna().
    if om is not None:
        pcr_val = om.get("pcr")
        iv_val  = om.get("iv_percentile")
        oi_val  = om.get("oi_buildup_signal")
        if pcr_val is not None:
            feats["pcr"] = float(pcr_val)
        if iv_val is not None:
            feats["iv_percentile"] = float(iv_val)
        if oi_val is not None:
            feats["oi_buildup"] = _oi_encode(str(oi_val))

    idx = m.index
    hod = []
    dow = []
    mso = []
    for t in idx:
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            ts = ts.tz_localize(IST)
        else:
            ts = ts.tz_convert(IST)
        hod.append(int(ts.hour))
        dow.append(int(ts.dayofweek))
        open_mins = 9 * 60 + 15
        cur = ts.hour * 60 + ts.minute
        mso.append(int(max(0, cur - open_mins)))

    feats["hour_of_day"] = hod
    feats["day_of_week"] = dow
    feats["minutes_since_open"] = mso

    feats = feats.dropna()
    return feats


def label_outcomes(
    df_5m: pd.DataFrame,
    lookahead: int = 6,
    threshold: float = 0.01,
) -> pd.Series:
    """
    Label each bar for directional move within ``lookahead`` bars.

    Args:
        df_5m: 5m data with ``High``, ``Low``, ``Close``.
        lookahead: Forward bars to inspect.
        threshold: Fractional move threshold vs close.

    Returns:
        Series aligned to ``df_5m`` index: ``1`` CALL, ``-1`` PUT, ``0`` neutral.
    """
    if df_5m is None or df_5m.empty:
        raise ValueError("df_5m is empty")
    close = df_5m["Close"].values
    high = df_5m["High"].values
    low = df_5m["Low"].values
    n = len(df_5m)
    out = np.full(n, np.nan)
    for i in range(n):
        end = min(n, i + 1 + lookahead)
        if end <= i + 1:
            continue
        c = close[i]
        win_h = high[i + 1 : end]
        win_l = low[i + 1 : end]
        if len(win_h) == 0:
            continue
        up = c * (1.0 + threshold)
        dn = c * (1.0 - threshold)
        if np.max(win_h) > up:
            out[i] = 1.0
        elif np.min(win_l) < dn:
            out[i] = -1.0
        else:
            out[i] = 0.0
    return pd.Series(out, index=df_5m.index)


def train_model(
    features: pd.DataFrame,
    labels: pd.Series,
    model_path: str | Path = "model.joblib",
) -> dict[str, Any]:
    """
    Train XGBoost multi-class model with walk-forward 70/30 split.

    Args:
        features: Feature matrix.
        labels: Integer labels ``-1``, ``0``, ``1``.
        model_path: Path to save ``joblib`` model (includes feature columns list).

    Returns:
        Dict with ``accuracy`` and ``model`` keys.
    """
    if features.empty or labels.empty:
        raise ValueError("features and labels must be non-empty")
    common = features.index.intersection(labels.index)
    X = features.loc[common].copy()
    y = labels.loc[common].copy()
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]
    y_int = y.astype(int)

    map_y = {-1: 0, 0: 1, 1: 2}
    y_cls = y_int.map(map_y).astype(int)

    n = len(X)
    split = int(n * 0.7)
    if split < 10 or n - split < 5:
        raise ValueError("Not enough samples for walk-forward split")

    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y_cls.iloc[:split], y_cls.iloc[split:]

    dist = y_cls.value_counts().sort_index()
    logger.info(
        "Label distribution (train+val) — PUT:%s NEUTRAL:%s CALL:%s",
        dist.get(0, 0), dist.get(1, 0), dist.get(2, 0),
    )
    minority_ratio = min(dist.get(0, 0), dist.get(2, 0)) / max(dist.get(1, 1), 1)
    if minority_ratio < 0.05:
        logger.warning(
            "Severe class imbalance (minority=%.1f%% of NEUTRAL). "
            "Consider lowering label_threshold in run_training_pipeline.",
            minority_ratio * 100,
        )

    weights = compute_sample_weight("balanced", y_train)

    model = _create_classifier()
    model.fit(X_train, y_train, sample_weight=weights)
    pred = model.predict(X_val)
    acc = float(accuracy_score(y_val, pred))
    logger.info("Validation accuracy: %.4f", acc)
    report = classification_report(
        y_val,
        pred,
        labels=[0, 1, 2],
        target_names=["PUT", "NEUTRAL", "CALL"],
        zero_division=0,
        output_dict=True,
    )
    logger.info("\n%s", classification_report(
        y_val, pred, labels=[0, 1, 2],
        target_names=["PUT", "NEUTRAL", "CALL"], zero_division=0,
    ))
    call_recall = report.get("CALL", {}).get("recall", 0.0)
    put_recall  = report.get("PUT",  {}).get("recall", 0.0)
    if call_recall < 0.10 or put_recall < 0.10:
        logger.warning(
            "Model is not predicting directional signals reliably "
            "(CALL recall=%.0f%%, PUT recall=%.0f%%). "
            "Retrain with a lower threshold for better balance.",
            call_recall * 100, put_recall * 100,
        )

    path = Path(model_path)
    payload = {"model": model, "feature_columns": list(X.columns)}
    joblib.dump(payload, path)
    _load_model_bundle.cache_clear()
    logger.info("Saved model to %s", path)
    return {"accuracy": acc, "model": model}


@lru_cache(maxsize=4)
def _load_model_bundle(model_path: str) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def predict_signal(
    features_row: pd.Series,
    model_path: str | Path = "model.joblib",
) -> dict[str, Any]:
    """
    Run inference for one feature row.

    Args:
        features_row: Single row aligned with training columns.
        model_path: Path to trained joblib bundle.

    Returns:
        Dict with ``signal``, ``confidence``, ``probabilities``.
    """
    path_str = str(Path(model_path))
    bundle = _load_model_bundle(path_str)
    model: Any = bundle["model"]
    cols: list[str] = bundle["feature_columns"]
    x = features_row.reindex(cols).astype(float).values.reshape(1, -1)
    proba = model.predict_proba(x)[0]
    inv_map = {0: "PUT", 1: "NEUTRAL", 2: "CALL"}
    classes = list(model.classes_)
    pmap: dict[str, float] = {}
    for i, c in enumerate(classes):
        pmap[inv_map[int(c)]] = float(proba[i])
    full = {
        "CALL": pmap.get("CALL", 0.0),
        "PUT": pmap.get("PUT", 0.0),
        "NEUTRAL": pmap.get("NEUTRAL", 0.0),
    }
    idx_max = int(np.argmax(proba))
    cls = int(classes[idx_max])
    label = inv_map[cls]
    conf = float(proba[idx_max])
    sig = "NO TRADE"
    if conf > 0.65 and label == "CALL":
        sig = "CALL"
    elif conf > 0.65 and label == "PUT":
        sig = "PUT"
    return {
        "signal": sig,
        "confidence": conf,
        "probabilities": full,
    }


def run_training_pipeline(
    lookback_days: int = 365,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    End-to-end: download data, build features, label, save model.

    Args:
        lookback_days: History window for downloads.
        model_path: Output ``joblib`` path (defaults to package ``model.joblib``).

    Returns:
        Dict from ``train_model`` with ``accuracy`` and ``model`` keys,
        or empty dict if training was aborted.
    """
    import data_feed
    import options_chain

    out_path = Path(model_path) if model_path is not None else _MODEL_PATH_DEFAULT
    logger.info("Starting training pipeline, lookback_days=%s out=%s", lookback_days, out_path)
    df5 = data_feed.fetch_single("^NSEI", "5m", min(lookback_days, 60))
    df15 = data_feed.fetch_single("^NSEI", "15m", min(lookback_days, 60))
    df1h = data_feed.fetch_single("^NSEI", "1h", lookback_days)
    if df5 is None or df15 is None or df1h is None:
        logger.error("Training aborted: missing OHLCV")
        return {}
    df5 = indicators.add_all_indicators(df5)
    df15 = indicators.add_all_indicators(df15)
    df1h = indicators.add_all_indicators(df1h)
    # Use get_best_available_metrics (proxy → nsetools) instead of the Akamai-blocked
    # direct NSE API. During training, options features add signal context if available.
    om = options_chain.get_best_available_metrics()
    feats = build_features(df5, df15, df1h, om)
    # 0.004 (0.4%) over 6×5m bars is a realistic NIFTY intraday move threshold.
    # The original 1% caused ~96% NEUTRAL labels making the model useless.
    labels = label_outcomes(df5, lookahead=6, threshold=0.004)
    common = feats.index.intersection(labels.index)
    feats = feats.loc[common]
    labels = labels.loc[common].dropna()
    feats = feats.loc[labels.index]
    return train_model(feats, labels, model_path=out_path)


def run_kaggle_training_pipeline(
    model_path: str | Path | None = None,
    file_path: str = "data.csv",
    lookahead_days: int = 10,
    label_threshold: float = 0.01,
) -> dict[str, Any]:
    """
    Train the XGBoost classifier on Kaggle daily NIFTY history.

    Daily bars map to the ``5m`` feature slot; weekly and month-end bars proxy
    ``15m`` and ``1h`` for indicator alignment. Options features use neutral defaults.

    Args:
        model_path: Where to save ``model.joblib`` (defaults to package path).
        file_path: CSV name inside the Kaggle dataset (default ``data.csv``).
        lookahead_days: Forward window (trading days) for outcome labels.
        label_threshold: Fractional move threshold for CALL/PUT labels.

    Returns:
        Dict from ``train_model`` (includes ``accuracy`` and ``model``).
    """
    out_path = Path(model_path) if model_path is not None else _MODEL_PATH_DEFAULT
    logger.info("Kaggle training pipeline → %s", out_path)

    raw = load_nifty_kaggle_dataframe(file_path=file_path)
    df5, df15, df1h = prepare_daily_as_multiframe(raw)

    df5 = indicators.add_all_indicators(df5)
    df15 = indicators.add_all_indicators(df15)
    df1h = indicators.add_all_indicators(df1h)

    om: dict[str, Any] = {
        "pcr": 1.0,
        "iv_percentile": 50.0,
        "oi_buildup_signal": "neutral",
    }
    feats = build_features(df5, df15, df1h, om)
    labels = label_outcomes(df5, lookahead=lookahead_days, threshold=label_threshold)
    common = feats.index.intersection(labels.index)
    feats = feats.loc[common]
    labels = labels.loc[common].dropna()
    feats = feats.loc[labels.index]

    result = train_model(feats, labels, model_path=out_path)
    logger.info("Kaggle pipeline validation accuracy: %.4f", result["accuracy"])
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    out = run_kaggle_training_pipeline()
    print("Validation accuracy (walk-forward 30% holdout):", out["accuracy"])
