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


def macd(
    series: pd.Series, 
    fast: int = 12, 
    slow: int = 26, 
    signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    A key indicator from Andrew Aziz's book for confirming trend direction
    and momentum in both daily and intraday timeframes.
    
    Args:
        series: Price series (typically close prices)
        fast: Fast EMA period (default 12)
        slow: Slow EMA period (default 26)
        signal: Signal line EMA period (default 9)
        
    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """
    Calculate RSI (Relative Strength Index).
    
    Useful for identifying overbought/oversold conditions and
    confirming reversals.
    
    Args:
        series: Price series (typically close prices)
        window: RSI period (default 14)
        
    Returns:
        RSI values (0-100)
    """
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def bollinger_bands(
    series: pd.Series, 
    window: int = 20, 
    num_std: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bollinger Bands.
    
    Useful for identifying volatility squeezes before breakouts.
    
    Args:
        series: Price series (typically close prices)
        window: SMA period (default 20)
        num_std: Number of standard deviations (default 2.0)
        
    Returns:
        Tuple of (upper_band, middle_band, lower_band)
    """
    middle = sma(series, window)
    std = series.rolling(window=window).std()
    upper = middle + (std * num_std)
    lower = middle - (std * num_std)
    return upper, middle, lower

