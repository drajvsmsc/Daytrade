from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.indicators import vwap
from daytrade.models import StrategySignal
from .base import StrategyAgent


class VWAPAgent(StrategyAgent):
    name = "vwap"
    setup = "VWAP Reclaim"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 10:
                continue
            bars = intraday.tail(20).reset_index(drop=True)
            bars["vwap"] = vwap(bars)
            last = bars.iloc[-1]
            prev = bars.iloc[-4:-1]

            reclaim = last["close"] > last["vwap"] and (prev["close"] < prev["vwap"]).all()
            if reclaim:
                entry = float(last["close"] + 0.01)
                stop = float(last["vwap"] - 0.02)
                risk = entry - stop
                if risk <= 0:
                    continue
                target = entry + 2 * risk
                signals.append(
                    StrategySignal(
                        symbol=symbol,
                        setup=self.setup,
                        score=70.0,
                        entry=entry,
                        stop=stop,
                        target=target,
                        rr=2.0,
                        shares=0,
                        risk_per_share=risk,
                        risk_dollars=0.0,
                        status="candidate",
                        reasons=["Price reclaimed VWAP after trading below"],
                    )
                )
        return signals
