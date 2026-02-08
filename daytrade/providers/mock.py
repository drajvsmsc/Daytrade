from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from .base import MarketDataProvider


@dataclass
class MockConfig:
    symbols: List[str]


class MockProvider(MarketDataProvider):
    def __init__(self, config: MockConfig) -> None:
        self.config = config
        self.data = _generate_mock_data(config.symbols)

    def get_daily(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        return self.data[symbol]["daily"].tail(lookback_days).copy()

    def get_intraday(self, symbol: str, interval: str, lookback_days: int, prepost: bool = False) -> pd.DataFrame:
        return self.data[symbol]["intraday"].copy()


def _generate_mock_data(symbols: List[str]) -> Dict[str, Dict[str, pd.DataFrame]]:
    output: Dict[str, Dict[str, pd.DataFrame]] = {}
    base_date = datetime.utcnow().date()

    for i, symbol in enumerate(symbols):
        daily_rows = []
        price = 50 + i * 10
        for day in range(30):
            date = datetime.combine(base_date - timedelta(days=30 - day), datetime.min.time())
            open_p = price + np.random.uniform(-1, 1)
            high = open_p + np.random.uniform(1, 3)
            low = open_p - np.random.uniform(1, 3)
            close = open_p + np.random.uniform(-1, 1)
            volume = 1_000_000 + i * 100_000 + np.random.randint(-100000, 100000)
            daily_rows.append({"date": date, "open": open_p, "high": high, "low": low, "close": close, "volume": volume})
            price = close
        daily_df = pd.DataFrame(daily_rows)

        # Intraday mock: create a bullish setup for first two symbols
        intraday_rows = []
        start_dt = datetime.combine(base_date, datetime.min.time()) + timedelta(hours=9, minutes=15)
        price = daily_df.iloc[-1]["close"]
        for bar in range(60):
            ts = start_dt + timedelta(minutes=5 * bar)
            drift = 0.05 if i < 2 else -0.02 if i == 2 else 0.01
            open_p = price
            close = price + np.random.uniform(-0.2, 0.5) + drift
            high = max(open_p, close) + np.random.uniform(0.1, 0.4)
            low = min(open_p, close) - np.random.uniform(0.1, 0.3)
            volume = 50_000 + np.random.randint(-5000, 5000)
            intraday_rows.append({"date": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": volume})
            price = close
        intraday_df = pd.DataFrame(intraday_rows)
        output[symbol] = {"daily": daily_df, "intraday": intraday_df}
    return output
