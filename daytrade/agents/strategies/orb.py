from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.indicators import opening_range
from daytrade.models import StrategySignal
from .base import StrategyAgent


class ORBAgent(StrategyAgent):
    name = "orb"
    setup = "ORB"

    def __init__(self, minutes: int = 5) -> None:
        self.minutes = minutes

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 5:
                continue
            bars = intraday.reset_index(drop=True)
            or_high, or_low = opening_range(bars, self.minutes)
            last = bars.iloc[-1]

            if last["close"] > or_high:
                entry = float(or_high + 0.01)
                stop = float(or_low - 0.01)
                risk = entry - stop
                if risk <= 0:
                    continue
                target = entry + 2 * risk
                signals.append(
                    StrategySignal(
                        symbol=symbol,
                        setup=f"ORB {self.minutes}m",
                        score=72.0,
                        entry=entry,
                        stop=stop,
                        target=target,
                        rr=2.0,
                        shares=0,
                        risk_per_share=risk,
                        risk_dollars=0.0,
                        status="candidate",
                        reasons=["Breakout above opening range"],
                    )
                )

            if last["close"] < or_low:
                entry = float(or_low - 0.01)
                stop = float(or_high + 0.01)
                risk = stop - entry
                if risk <= 0:
                    continue
                target = entry - 2 * risk
                signals.append(
                    StrategySignal(
                        symbol=symbol,
                        setup=f"ORB {self.minutes}m",
                        score=72.0,
                        entry=entry,
                        stop=stop,
                        target=target,
                        rr=2.0,
                        shares=0,
                        risk_per_share=risk,
                        risk_dollars=0.0,
                        status="candidate",
                        reasons=["Breakdown below opening range"],
                    )
                )
        return signals
