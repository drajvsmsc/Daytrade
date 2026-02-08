from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.indicators import ema
from daytrade.models import StrategySignal
from .base import StrategyAgent


class MovingAverageTrendAgent(StrategyAgent):
    name = "ma_trend"
    setup = "Moving Average Trend"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 20:
                continue
            bars = intraday.tail(40).reset_index(drop=True)
            bars["ema9"] = ema(bars["close"], 9)
            bars["ema20"] = ema(bars["close"], 20)
            last = bars.iloc[-1]
            prev = bars.iloc[-2]

            if last["ema9"] <= last["ema20"]:
                continue

            pullback = prev["low"] <= prev["ema9"] and last["close"] > last["ema9"]
            if not pullback:
                continue

            entry = float(last["close"] + 0.01)
            stop = float(prev["low"] - 0.01)
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + 2 * risk
            signals.append(
                StrategySignal(
                    symbol=symbol,
                    setup=self.setup,
                    score=68.0,
                    entry=entry,
                    stop=stop,
                    target=target,
                    rr=2.0,
                    shares=0,
                    risk_per_share=risk,
                    risk_dollars=0.0,
                    status="candidate",
                    reasons=["9 EMA pullback in uptrend"],
                )
            )
        return signals
