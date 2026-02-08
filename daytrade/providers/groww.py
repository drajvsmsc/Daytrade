from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pandas as pd
import requests

from .base import MarketDataProvider


@dataclass
class GrowwConfig:
    base_url: str
    ohlcv_endpoint: str
    headers_template: Dict[str, str]
    timeout_sec: int
    max_retries: int
    backoff_sec: float
    params: Dict[str, Any]
    param_mapping: Dict[str, str]


class GrowwProvider(MarketDataProvider):
    def __init__(self, config: GrowwConfig, api_key: Optional[str]) -> None:
        self.config = config
        self.api_key = api_key

    def get_daily(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end = datetime.utcnow()
        start = end - timedelta(days=lookback_days)
        payload = self._request(symbol, start, end)
        return normalize_ohlcv_response(payload)

    def get_intraday(self, symbol: str, interval: str, lookback_days: int, prepost: bool = False) -> pd.DataFrame:
        # Groww intraday is not used here. Return empty frame and rely on fallback.
        return pd.DataFrame()

    def _request(self, symbol: str, start: datetime, end: datetime) -> Any:
        url = self.config.base_url.rstrip("/") + self.config.ohlcv_endpoint
        params = dict(self.config.params)
        params[self.config.param_mapping.get("symbol", "trading_symbol")] = symbol
        params[self.config.param_mapping.get("start", "start_time")] = start.strftime("%Y-%m-%d %H:%M:%S")
        params[self.config.param_mapping.get("end", "end_time")] = end.strftime("%Y-%m-%d %H:%M:%S")
        headers = {}
        for key, value in self.config.headers_template.items():
            headers[key] = str(value).replace("{api_key}", self.api_key or "")
        response = requests.get(url, headers=headers, params=params, timeout=self.config.timeout_sec)
        response.raise_for_status()
        return response.json()


def normalize_ohlcv_response(payload: Any) -> pd.DataFrame:
    candles = []
    if isinstance(payload, dict):
        payload = payload.get("payload") or payload
        candles = payload.get("candles", []) if isinstance(payload, dict) else []
    rows = []
    for item in candles:
        if not isinstance(item, (list, tuple)) or len(item) < 6:
            continue
        ts = item[0]
        ts_val = float(ts)
        if ts_val > 1e12:
            ts_val /= 1000.0
        dt = datetime.fromtimestamp(ts_val, tz=timezone.utc)
        rows.append(
            {
                "date": dt,
                "open": item[1],
                "high": item[2],
                "low": item[3],
                "close": item[4],
                "volume": item[5],
            }
        )
    return pd.DataFrame(rows)
