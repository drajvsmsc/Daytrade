from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.models import StrategySignal
from .base import StrategyAgent


class BullFlagAgent(StrategyAgent):
    name = "bull_flag"
    setup = "Bull Flag"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 30:
                continue
            bars = intraday.tail(30).reset_index(drop=True)

            impulse = bars.iloc[:15]
            flag = bars.iloc[15:25]

            impulse_move = impulse["high"].max() - impulse["low"].min()
            if impulse_move <= 0:
                continue

            flag_range = flag["high"].max() - flag["low"].min()
            if flag_range > impulse_move * 0.5:
                continue

            if flag["volume"].mean() > impulse["volume"].mean():
                continue

            breakout = bars.iloc[-1]["close"] > flag["high"].max()
            if not breakout:
                continue

            entry = float(flag["high"].max() + 0.01)
            stop = float(flag["low"].min() - 0.01)
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + 2 * risk

            score = min(100.0, 60 + (impulse_move / impulse["low"].min()) * 50)

            signals.append(
                StrategySignal(
                    symbol=symbol,
                    setup=self.setup,
                    score=float(score),
                    entry=entry,
                    stop=stop,
                    target=target,
                    rr=2.0,
                    shares=0,
                    risk_per_share=risk,
                    risk_dollars=0.0,
                    status="candidate",
                    reasons=["Impulse move + tight consolidation + breakout"],
                )
            )
        return signals
