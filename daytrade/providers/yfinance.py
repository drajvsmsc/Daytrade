from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from .base import MarketDataProvider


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
        frame = yf.download(
            symbol,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=self.config.auto_adjust,
            progress=False,
            threads=False,
        )
        return self._normalize(frame)

    def get_intraday(self, symbol: str, interval: str, lookback_days: int, prepost: bool = False) -> pd.DataFrame:
        symbol = self._normalize_symbol(symbol)
        end = datetime.utcnow()
        start = end - timedelta(days=lookback_days)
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
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [col[0] if col[0] else col[1] for col in frame.columns]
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
