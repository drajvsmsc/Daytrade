from __future__ import annotations

import logging
from datetime import time
from typing import Dict, List

import pandas as pd

from daytrade.config import Config
from daytrade.indicators import atr, relative_volume
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


class UniverseAgent(BaseAgent):
    name = "universe"

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        if progress is not None:
            progress.set_stage("stocks_in_play", status="Filtering Stocks in Play")

        daily_data: Dict[str, pd.DataFrame] = ctx.get("daily_data", {})
        intraday_data: Dict[str, pd.DataFrame] = ctx.get("intraday_data", {})
        symbols: List[str] = ctx.get("symbols", [])

        rows = []
        for symbol in symbols:
            daily = daily_data.get(symbol, pd.DataFrame())
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if daily.empty or intraday.empty:
                continue

            daily = daily.sort_values("date")
            intraday = intraday.sort_values("date")

            last_close = float(daily.iloc[-1]["close"])
            prev_close = float(daily.iloc[-2]["close"]) if len(daily) > 1 else last_close
            avg_volume = float(daily.tail(20)["volume"].mean())
            atr_series = atr(daily["high"], daily["low"], daily["close"], window=14)
            atr_value = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0

            first_bar = intraday.iloc[0]
            open_price = float(first_bar["open"])
            gap_pct = ((open_price - prev_close) / prev_close) * 100 if prev_close else 0.0

            current_volume = float(intraday["volume"].sum())
            rel_vol = relative_volume(current_volume, avg_volume)

            premarket_volume = self._premarket_volume(intraday, config)

            rows.append(
                {
                    "symbol": symbol,
                    "last_price": last_close,
                    "gap_pct": gap_pct,
                    "rel_volume": rel_vol,
                    "avg_volume": avg_volume,
                    "atr": atr_value,
                    "premarket_volume": premarket_volume,
                }
            )

        frame = pd.DataFrame(rows)
        if frame.empty:
            ctx.put("stocks_in_play_base", pd.DataFrame())
            return ctx

        filtered = self._apply_filters(frame, config)
        ctx.put("stocks_in_play_base", filtered)
        return ctx

    def _apply_filters(self, frame: pd.DataFrame, config: Config) -> pd.DataFrame:
        min_price = float(config.get("filters.min_price", 0))
        max_price = float(config.get("filters.max_price", 1e9))
        min_avg_volume = float(config.get("filters.min_avg_volume", 0))
        min_atr = float(config.get("filters.min_atr", 0))
        min_rel_volume = float(config.get("filters.min_rel_volume", 0))
        min_gap_pct = float(config.get("filters.min_gap_pct", 0))

        filtered = frame[
            (frame["last_price"] >= min_price)
            & (frame["last_price"] <= max_price)
            & (frame["avg_volume"] >= min_avg_volume)
            & (frame["atr"] >= min_atr)
            & (frame["rel_volume"] >= min_rel_volume)
            & (frame["gap_pct"].abs() >= min_gap_pct)
        ]
        return filtered

    def _premarket_volume(self, intraday: pd.DataFrame, config: Config) -> float:
        session_start = config.get("market.session_start", "09:30:00")
        premarket_end = config.get("market.premarket_end", "09:30:00")
        if intraday.empty:
            return 0.0
        intraday = intraday.copy()
        intraday["time"] = intraday["date"].dt.time
        start = time.fromisoformat(premarket_end)
        premarket = intraday[intraday["time"] < start]
        return float(premarket["volume"].sum()) if not premarket.empty else 0.0
