from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.indicators import support_resistance_levels
from daytrade.models import StrategySignal
from .base import StrategyAgent


class SupportResistanceAgent(StrategyAgent):
    name = "support_resistance"
    setup = "Support/Resistance"

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 20:
                continue
            bars = intraday.tail(40).reset_index(drop=True)
            support, resistance = support_resistance_levels(bars, lookback=20)
            last = bars.iloc[-1]

            if support and abs(last["close"] - support) / support < 0.003:
                entry = float(last["close"] + 0.01)
                stop = float(support - 0.05)
                risk = entry - stop
                if risk > 0:
                    target = entry + 2 * risk
                    signals.append(
                        StrategySignal(
                            symbol=symbol,
                            setup="Support Bounce",
                            score=65.0,
                            entry=entry,
                            stop=stop,
                            target=target,
                            rr=2.0,
                            shares=0,
                            risk_per_share=risk,
                            risk_dollars=0.0,
                            status="candidate",
                            reasons=["Price near support"],
                        )
                    )

            if resistance and abs(last["close"] - resistance) / resistance < 0.003:
                entry = float(last["close"] - 0.01)
                stop = float(resistance + 0.05)
                risk = stop - entry
                if risk > 0:
                    target = entry - 2 * risk
                    signals.append(
                        StrategySignal(
                            symbol=symbol,
                            setup="Resistance Fade",
                            score=65.0,
                            entry=entry,
                            stop=stop,
                            target=target,
                            rr=2.0,
                            shares=0,
                            risk_per_share=risk,
                            risk_dollars=0.0,
                            status="candidate",
                            reasons=["Price near resistance"],
                        )
                    )
        return signals
