from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd


class MarketDataProvider(ABC):
    @abstractmethod
    def get_daily(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_intraday(self, symbol: str, interval: str, lookback_days: int, prepost: bool = False) -> pd.DataFrame:
        raise NotImplementedError

    def get_premarket(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        return None
