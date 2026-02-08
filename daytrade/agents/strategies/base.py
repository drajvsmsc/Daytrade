from __future__ import annotations

from typing import Dict, List

import pandas as pd

from daytrade.models import StrategySignal


class StrategyAgent:
    name = "strategy"
    setup = ""

    def run(self, stocks_in_play: pd.DataFrame, intraday_data: Dict[str, pd.DataFrame]) -> List[StrategySignal]:
        raise NotImplementedError
