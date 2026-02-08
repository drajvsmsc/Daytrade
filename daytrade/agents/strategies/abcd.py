from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from daytrade.models import StrategySignal
from .base import StrategyAgent


class ABCDAgent(StrategyAgent):
    name = "abcd"
    setup = "ABCD"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 20:
                continue
            bars = intraday.tail(25).reset_index(drop=True)

            a_range = bars.iloc[:6]
            b_range = bars.iloc[6:13]
            c_range = bars.iloc[13:20]

            a = float(a_range["low"].min())
            b = float(b_range["high"].max())
            c = float(c_range["low"].min())
            d = float(bars.iloc[-1]["close"])

            move = b - a
            if move <= 0 or b < a * 1.01:
                continue

            retrace = (c - a) / move if move else 0
            if retrace < 0.3 or retrace > 0.7:
                continue

            if d <= b:
                continue

            entry = b + 0.01
            stop = c - 0.01
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + 2 * risk
            score = min(100.0, 50 + (move / a) * 100)

            signals.append(
                StrategySignal(
                    symbol=symbol,
                    setup=self.setup,
                    score=float(score),
                    entry=float(entry),
                    stop=float(stop),
                    target=float(target),
                    rr=2.0,
                    shares=0,
                    risk_per_share=risk,
                    risk_dollars=0.0,
                    status="candidate",
                    reasons=["Impulse move + healthy retracement + breakout"],
                )
            )
        return signals
