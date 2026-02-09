from __future__ import annotations

import asyncio
from typing import Optional

from daytrade.config import Config
from daytrade.progress import ProgressTracker
from .base import AgentContext
from .data_agent import DataAgent
from .universe import UniverseAgent
from .catalyst import CatalystAgent
from .risk import RiskAgent
from .report import ReportAgent
from .strategies.abcd import ABCDAgent
from .strategies.bull_flag import BullFlagAgent, BearFlagAgent
from .strategies.reversal import ReversalAgent
from .strategies.vwap import VWAPAgent
from .strategies.ma_trend import MovingAverageTrendAgent
from .strategies.support_resistance import SupportResistanceAgent
from .strategies.orb import ORBAgent
from .strategies.red_to_green import RedToGreenAgent
from .strategies.vwap_false_breakout import VWAPFalseBreakoutAgent
from .trend_filter import TrendFilterAgent
from .intraday_scanner import IntradayScannerAgent


class Coordinator:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.data_agent = DataAgent()
        self.universe_agent = UniverseAgent()
        self.catalyst_agent = CatalystAgent()
        self.intraday_scanner_agent = IntradayScannerAgent()  # Aziz Plan B
        self.risk_agent = RiskAgent()
        self.report_agent = ReportAgent()
        self.trend_filter_agent = TrendFilterAgent()

        self.strategy_agents = [
            ABCDAgent(entry_mode="both"),  # Both breakout and support entries
            BullFlagAgent(),
            BearFlagAgent(),  # Short-side flag pattern
            ReversalAgent(),
            VWAPAgent(),
            MovingAverageTrendAgent(),
            SupportResistanceAgent(),
            ORBAgent(minutes=5),
            ORBAgent(minutes=15),
            # New strategies from Andrew Aziz's book
            RedToGreenAgent(),
            VWAPFalseBreakoutAgent(),
        ]

    def run(
        self,
        provider_mode: Optional[str] = None,
        progress: Optional[ProgressTracker] = None,
        index_filter: Optional[str] = None,
    ) -> AgentContext:
        ctx = AgentContext(config=self.config)
        if provider_mode:
            ctx.put("provider_mode", provider_mode)
        if progress is not None:
            ctx.put("progress", progress)
        if index_filter:
            ctx.put("index_filter", index_filter)
        return asyncio.run(self._run_pipeline(ctx))

    async def _run_pipeline(self, ctx: AgentContext) -> AgentContext:
        ctx = await self.data_agent.run(ctx)
        ctx = await self.universe_agent.run(ctx)
        ctx = await self.catalyst_agent.run(ctx)
        
        # Aziz Plan B: When gappers are scarce, scan for intraday setups
        ctx = await self.intraday_scanner_agent.run(ctx)

        stocks_in_play = ctx.get("stocks_in_play")
        intraday_data = ctx.get("intraday_data")

        signals = {}
        if stocks_in_play is not None and intraday_data is not None:
            for agent in self.strategy_agents:
                signals[agent.name] = agent.run(stocks_in_play, intraday_data)
        ctx.put("signals", signals)

        # Apply trend confirmation filter (Andrew Aziz's Triple Screen)
        ctx = await self.trend_filter_agent.run(ctx)

        ctx = await self.risk_agent.run(ctx)
        ctx = await self.report_agent.run(ctx)
        return ctx
