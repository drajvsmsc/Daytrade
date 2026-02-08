from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=window).mean()


def vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol = df["volume"].cumsum()
    cum_tp_vol = (tp * df["volume"]).cumsum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)


def relative_volume(current_volume: float, avg_volume: float) -> float:
    if avg_volume == 0:
        return 0.0
    return float(current_volume / avg_volume)


def opening_range(df: pd.DataFrame, minutes: int) -> Tuple[float, float]:
    if df.empty:
        return (np.nan, np.nan)
    window = df.head(max(1, minutes // 5))
    return float(window["high"].max()), float(window["low"].min())


def support_resistance_levels(df: pd.DataFrame, lookback: int = 20) -> Tuple[float, float]:
    if df.empty:
        return (np.nan, np.nan)
    recent = df.tail(lookback)
    return float(recent["low"].min()), float(recent["high"].max())
