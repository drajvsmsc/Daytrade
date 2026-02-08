from __future__ import annotations

import logging
from typing import Dict, Optional

import pandas as pd

from daytrade.config import Config
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


MOCK_CATALYSTS: Dict[str, Dict[str, object]] = {
    "RELIANCE": {"type": "earnings", "confidence": 0.8, "unique": True},
    "TCS": {"type": "guidance", "confidence": 0.7, "unique": True},
    "INFY": {"type": "analyst_upgrade", "confidence": 0.75, "unique": True},
    "HDFCBANK": {"type": "news", "confidence": 0.6, "unique": True},
    "ICICIBANK": {"type": "macro", "confidence": 0.4, "unique": False},
}


class CatalystAgent(BaseAgent):
    name = "catalyst"

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        if progress is not None:
            progress.set_stage("catalyst", status="Scoring catalysts")

        base: pd.DataFrame = ctx.get("stocks_in_play_base", pd.DataFrame())
        if base.empty:
            ctx.put("stocks_in_play", pd.DataFrame())
            return ctx

        rows = []
        for _, row in base.iterrows():
            symbol = row["symbol"]
            catalyst = MOCK_CATALYSTS.get(symbol)
            if catalyst is None:
                catalyst_type = "unknown"
                confidence = 0.2
                unique = False
            else:
                catalyst_type = str(catalyst.get("type"))
                confidence = float(catalyst.get("confidence"))
                unique = bool(catalyst.get("unique"))

            rows.append(
                {
                    **row.to_dict(),
                    "catalyst_type": catalyst_type,
                    "catalyst_confidence": confidence,
                    "catalyst_unique": unique,
                }
            )

        frame = pd.DataFrame(rows)
        gated = self._apply_catalyst_gate(frame, config)
        ctx.put("stocks_in_play", gated)
        return ctx

    def _apply_catalyst_gate(self, frame: pd.DataFrame, config: Config) -> pd.DataFrame:
        require_catalyst = bool(config.get("stocks_in_play.require_catalyst", True))
        min_conf = float(config.get("stocks_in_play.min_catalyst_confidence", 0.6))
        prefer_unique = bool(config.get("stocks_in_play.prefer_unique_catalyst", True))

        if not require_catalyst:
            return frame

        gated = frame[frame["catalyst_confidence"] >= min_conf]
        if prefer_unique:
            gated = gated[gated["catalyst_unique"] == True]
        return gated
