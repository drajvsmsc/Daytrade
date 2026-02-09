from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

from daytrade.config import Config
from daytrade.providers import (
    GrowwConfig,
    GrowwProvider,
    MockConfig,
    MockProvider,
    YFinanceConfig,
    YFinanceProvider,
)
from daytrade.providers.base import MarketDataProvider
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


@dataclass
class DataBundle:
    daily: Dict[str, pd.DataFrame]
    intraday: Dict[str, pd.DataFrame]


class DataAgent(BaseAgent):
    name = "data"

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        provider_mode = ctx.get("provider_mode", config.get("app.provider_mode", "groww_fallback"))
        index_filter = ctx.get("index_filter", "all")

        symbols = self._load_universe(config, provider_mode, index_filter)
        if progress is not None:
            progress.set_stage("data_fetch", status=f"Fetching market data ({len(symbols)} symbols)")
            progress.set_total(len(symbols))

        daily_lookback = int(config.get("daily.lookback_days", 30))
        intraday_lookback = int(config.get("intraday.lookback_days", 5))
        interval = str(config.get("intraday.interval", "5m"))

        daily_provider_chain, intraday_provider = self._build_providers(config, provider_mode)

        daily_data: Dict[str, pd.DataFrame] = {}
        intraday_data: Dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            daily = self._fetch_chain(daily_provider_chain, symbol, daily_lookback)
            intraday = intraday_provider.get_intraday(symbol, interval, intraday_lookback, prepost=True)
            daily_data[symbol] = self._normalize(daily)
            intraday_data[symbol] = self._normalize(intraday)
            if progress is not None:
                progress.advance(1)

        ctx.put("symbols", symbols)
        ctx.put("daily_data", daily_data)
        ctx.put("intraday_data", intraday_data)
        return ctx

    def _load_universe(self, config: Config, provider_mode: str, index_filter: str = "all") -> List[str]:
        # Import nifty indices data
        try:
            from data.nifty_indices import get_index_symbols
        except ImportError:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "data"))
            from nifty_indices import get_index_symbols
        
        source = config.get("universe.source")
        max_symbols = int(config.get("universe.max_symbols", 0))
        
        # Get index symbols if a specific index is selected
        index_symbols = None
        if index_filter and index_filter.lower() != "all":
            index_symbols = get_index_symbols(index_filter)
            if index_symbols:
                # If a valid index is selected, use those symbols directly
                symbols = list(index_symbols)
                return symbols[:max_symbols] if max_symbols and len(symbols) > max_symbols else symbols
        
        if provider_mode == "mock":
            mock_symbols = config.get("universe.mock_symbols", [])
            if mock_symbols:
                symbols = [str(sym) for sym in mock_symbols]
                return symbols[:max_symbols] if max_symbols and len(symbols) > max_symbols else symbols
        if not source:
            return []
        if str(source).lower() == "groww":
            symbols = self._load_universe_from_groww(config)
            return symbols[:max_symbols] if max_symbols and len(symbols) > max_symbols else symbols
        source_text = str(source)
        if source_text.startswith("http://") or source_text.startswith("https://"):
            try:
                frame = pd.read_csv(source_text)
            except Exception as exc:
                logger.warning("universe_fetch_failed", extra={"extra": {"url": source_text, "error": str(exc)}})
                return []
            col = "symbol" if "symbol" in frame.columns else frame.columns[0]
            symbols = frame[col].dropna().astype(str).tolist()
            if max_symbols and len(symbols) > max_symbols:
                symbols = symbols[:max_symbols]
            return symbols
        path = Path(source)
        if not path.exists():
            logger.warning("universe_missing", extra={"extra": {"path": str(path)}})
            return []
        frame = pd.read_csv(path)
        col = "symbol" if "symbol" in frame.columns else frame.columns[0]
        symbols = frame[col].dropna().astype(str).tolist()
        if max_symbols and len(symbols) > max_symbols:
            symbols = symbols[:max_symbols]
        return symbols

    def _load_universe_from_groww(self, config: Config) -> List[str]:
        url = config.get("providers.groww.endpoints.symbols")
        if not url:
            logger.warning("groww_symbols_url_missing")
            return []
        try:
            response = requests.get(str(url), timeout=15)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
        except Exception as exc:
            logger.warning("groww_symbols_fetch_failed", extra={"extra": {"error": str(exc)}})
            return []

        frame.columns = [str(col).strip() for col in frame.columns]
        if "exchange" in frame.columns:
            frame = frame[frame["exchange"].astype(str).str.upper() == "NSE"]
        if "segment" in frame.columns:
            frame = frame[frame["segment"].astype(str).str.upper() == "CASH"]
        if "type" in frame.columns:
            frame = frame[frame["type"].astype(str).str.upper().isin(["EQ", "EQUITY"])]
        if "instrument_type" in frame.columns:
            frame = frame[frame["instrument_type"].astype(str).str.upper().isin(["EQ", "EQUITY"])]

        # Filter by series to only include regular equities (EQ series only)
        # Excludes: BE/BZ (Trade-to-Trade), SM/ST (SME stocks), SG (State Govt bonds), NCDs, etc.
        valid_equity_series = ["EQ"]
        if "series" in frame.columns:
            frame = frame[frame["series"].astype(str).str.upper().isin(valid_equity_series)]

        symbol_col = "trading_symbol" if "trading_symbol" in frame.columns else "symbol"
        if symbol_col not in frame.columns:
            return []
        symbols = frame[symbol_col].dropna().astype(str).tolist()
        symbols = [sym.strip() for sym in symbols if sym.strip()]
        return symbols

    def _build_providers(
        self, config: Config, provider_mode: str
    ) -> tuple[List[MarketDataProvider], MarketDataProvider]:
        if provider_mode == "mock":
            mock_provider = MockProvider(MockConfig(symbols=self._load_universe(config, provider_mode)))
            return [mock_provider], mock_provider

        yf_cfg = YFinanceConfig(
            interval=str(config.get("providers.yfinance.interval", "5m")),
            auto_adjust=bool(config.get("providers.yfinance.auto_adjust", False)),
            prepost=bool(config.get("providers.yfinance.prepost", True)),
            symbol_suffix=str(config.get("providers.yfinance.suffix", "")),
        )
        yfinance_provider = YFinanceProvider(yf_cfg)

        if provider_mode == "yfinance":
            return [yfinance_provider], yfinance_provider

        groww_cfg = GrowwConfig(
            base_url=config.get("providers.groww.base_url"),
            ohlcv_endpoint=config.get("providers.groww.endpoints.ohlcv"),
            headers_template=config.get("providers.groww.auth.headers", {}),
            timeout_sec=int(config.get("providers.groww.request.timeout_sec", 20)),
            max_retries=int(config.get("providers.groww.request.max_retries", 3)),
            backoff_sec=float(config.get("providers.groww.request.backoff_sec", 1.0)),
            params=config.get("providers.groww.request.params", {}),
            param_mapping=config.get("providers.groww.request.param_mapping", {}),
        )
        groww_provider = GrowwProvider(groww_cfg, api_key=os.environ.get("GROWW_API_KEY"))
        return [groww_provider, yfinance_provider], yfinance_provider

    def _fetch_chain(self, providers: List[MarketDataProvider], symbol: str, lookback_days: int) -> pd.DataFrame:
        for provider in providers:
            try:
                frame = provider.get_daily(symbol, lookback_days)
            except Exception as exc:
                logger.warning("provider_failed", extra={"extra": {"symbol": symbol, "provider": provider.__class__.__name__, "error": str(exc)}})
                frame = pd.DataFrame()
            if frame is not None and not frame.empty:
                return frame
        return pd.DataFrame()

    def _normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        
        # Handle MultiIndex columns from newer yfinance versions
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
            # Drop any duplicate columns that may result from the MultiIndex flattening
            frame = frame.loc[:, ~frame.columns.duplicated()]
        
        columns = {}
        for col in frame.columns:
            if isinstance(col, tuple):
                col = col[0] or col[1]
            columns[str(col).lower()] = col
        rename = {}
        for key in ("open", "high", "low", "close", "volume", "date"):
            if key in frame.columns:
                rename[key] = key
            elif key in columns:
                rename[columns[key]] = key
        frame = frame.rename(columns=rename)
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"], utc=False)
        return frame.dropna(subset=["open", "high", "low", "close", "volume"], how="any")
