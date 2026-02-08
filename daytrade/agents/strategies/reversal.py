from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.models import StrategySignal
from .base import StrategyAgent


class ReversalAgent(StrategyAgent):
    name = "reversal"
    setup = "Reversal"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 10:
                continue
            bars = intraday.tail(12).reset_index(drop=True)
            last = bars.iloc[-1]
            prev = bars.iloc[-2]

            vol_avg = bars["volume"].mean()
            vol_spike = last["volume"] > vol_avg * 1.5

            # Bullish reversal
            if last["low"] <= bars["low"].min() and last["close"] > prev["high"] and vol_spike:
                entry = float(last["high"] + 0.01)
                stop = float(last["low"] - 0.01)
                risk = entry - stop
                if risk > 0:
                    target = entry + 2 * risk
                    signals.append(
                        StrategySignal(
                            symbol=symbol,
                            setup="Bottom Reversal",
                            score=75.0,
                            entry=entry,
                            stop=stop,
                            target=target,
                            rr=2.0,
                            shares=0,
                            risk_per_share=risk,
                            risk_dollars=0.0,
                            status="candidate",
                            reasons=["Capitulation low + bullish reversal bar + volume spike"],
                        )
                    )

            # Bearish reversal
            if last["high"] >= bars["high"].max() and last["close"] < prev["low"] and vol_spike:
                entry = float(last["low"] - 0.01)
                stop = float(last["high"] + 0.01)
                risk = stop - entry
                if risk > 0:
                    target = entry - 2 * risk
                    signals.append(
                        StrategySignal(
                            symbol=symbol,
                            setup="Top Reversal",
                            score=75.0,
                            entry=entry,
                            stop=stop,
                            target=target,
                            rr=2.0,
                            shares=0,
                            risk_per_share=risk,
                            risk_dollars=0.0,
                            status="candidate",
                            reasons=["Exhaustion high + bearish reversal bar + volume spike"],
                        )
                    )
        return signals
