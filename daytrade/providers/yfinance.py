from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from .base import MarketDataProvider

logger = logging.getLogger(__name__)


@dataclass
class YFinanceConfig:
    interval: str
    auto_adjust: bool
    prepost: bool
    symbol_suffix: str = ""


class YFinanceProvider(MarketDataProvider):
    def __init__(self, config: YFinanceConfig) -> None:
        self.config = config

    def get_daily(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        symbol = self._normalize_symbol(symbol)
        end = datetime.utcnow()
        start = end - timedelta(days=lookback_days + 5)
        try:
            frame = yf.download(
                symbol,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=self.config.auto_adjust,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            logger.debug("yfinance_daily_failed", extra={"extra": {"symbol": symbol, "error": str(exc)}})
            return pd.DataFrame()
        return self._normalize(frame)

    def get_intraday(self, symbol: str, interval: str, lookback_days: int, prepost: bool = False) -> pd.DataFrame:
        symbol = self._normalize_symbol(symbol)
        end = datetime.utcnow()
        start = end - timedelta(days=lookback_days)
        try:
            frame = yf.download(
                symbol,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=self.config.auto_adjust,
                prepost=prepost or self.config.prepost,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            logger.debug("yfinance_intraday_failed", extra={"extra": {"symbol": symbol, "error": str(exc)}})
            return pd.DataFrame()
        return self._normalize(frame)

    def get_premarket(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        return self.get_intraday(symbol, interval=interval, lookback_days=1, prepost=True)

    def _normalize_symbol(self, symbol: str) -> str:
        suffix = self.config.symbol_suffix or ""
        if not suffix:
            return symbol
        if symbol.endswith(suffix):
            return symbol
        if "." in symbol:
            return symbol
        return f"{symbol}{suffix}"

    def _normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        # Handle MultiIndex columns from newer yfinance versions
        # yfinance 0.2.x+ returns columns like (Open, RELIANCE.NS), (Close, RELIANCE.NS), etc.
        if isinstance(frame.columns, pd.MultiIndex):
            # Take just the first level (Open, High, Low, Close, Volume, etc.)
            frame.columns = frame.columns.get_level_values(0)
        # Drop any duplicate columns that may result from the MultiIndex flattening
        frame = frame.loc[:, ~frame.columns.duplicated()]
        frame = frame.reset_index().rename(
            columns={
                "Date": "date",
                "Datetime": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        return frame
