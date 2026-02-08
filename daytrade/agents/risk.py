from __future__ import annotations

import logging
from typing import Dict, List

import pandas as pd

from daytrade.config import Config
from daytrade.models import StrategySignal
from daytrade.rules import enforce_core_rules
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):
    name = "risk"

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        if progress is not None:
            progress.set_stage("risk", status="Applying risk rules")

        stocks_in_play: pd.DataFrame = ctx.get("stocks_in_play", pd.DataFrame())
        signals_by_strategy: Dict[str, List[StrategySignal]] = ctx.get("signals", {})
        if stocks_in_play.empty or not signals_by_strategy:
            ctx.put("signals", {})
            return ctx

        sip_map = {row["symbol"]: row for _, row in stocks_in_play.iterrows()}

        account_size = float(config.get("risk.account_size", 0))
        max_risk_per_trade = float(config.get("risk.max_risk_per_trade", 0))
        max_risk_pct = float(config.get("risk.max_risk_pct", 0))
        min_rr = float(config.get("risk.min_rr", 2.0))

        risk_budget = max(max_risk_per_trade, account_size * max_risk_pct)

        filtered: Dict[str, List[StrategySignal]] = {}
        for strategy, signals in signals_by_strategy.items():
            accepted: List[StrategySignal] = []
            for signal in signals:
                sip = sip_map.get(signal.symbol)
                if sip is None:
                    continue

                rr = abs((signal.target - signal.entry) / (signal.entry - signal.stop)) if signal.entry != signal.stop else 0
                signal.rr = rr
                signal.risk_per_share = abs(signal.entry - signal.stop)
                signal.risk_dollars = risk_budget
                signal.shares = int(risk_budget / signal.risk_per_share) if signal.risk_per_share > 0 else 0

                rule_check = enforce_core_rules(
                    has_catalyst=bool(sip.get("catalyst_unique", False)),
                    rel_volume=float(sip.get("rel_volume", 0)),
                    min_rel_volume=float(config.get("filters.min_rel_volume", 0)),
                    rr=rr,
                    min_rr=min_rr,
                    holds_overnight=False,
                )

                if not rule_check.passed:
                    signal.status = "rejected"
                    signal.invalidations.extend(rule_check.reasons)
                    continue

                if signal.shares <= 0:
                    signal.status = "rejected"
                    signal.invalidations.append("Risk budget too small for this setup.")
                    continue

                signal.status = "accepted"
                accepted.append(signal)

            filtered[strategy] = accepted

        ctx.put("signals", filtered)
        return ctx
