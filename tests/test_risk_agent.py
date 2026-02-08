import asyncio
from pathlib import Path

import pandas as pd

from daytrade.agents.risk import RiskAgent
from daytrade.agents.base import AgentContext
from daytrade.config import Config
from daytrade.models import StrategySignal


def test_risk_agent_filters_by_rr():
    config = Config(raw={
        "risk": {"account_size": 100000, "max_risk_per_trade": 100, "max_risk_pct": 0.01, "min_rr": 2.0},
        "filters": {"min_rel_volume": 1.5},
    }, path=Path("/tmp"))

    ctx = AgentContext(config=config)
    sip = pd.DataFrame([
        {"symbol": "TEST", "rel_volume": 2.0, "catalyst_unique": True},
    ])
    ctx.put("stocks_in_play", sip)
    ctx.put("signals", {
        "abcd": [
            StrategySignal(
                symbol="TEST",
                setup="ABCD",
                score=70,
                entry=10,
                stop=9,
                target=10.5,  # RR = 0.5
                rr=0,
                shares=0,
                risk_per_share=1,
                risk_dollars=0,
                status="candidate",
            )
        ]
    })

    agent = RiskAgent()
    ctx = asyncio.run(agent.run(ctx))
    results = ctx.get("signals")["abcd"]
    assert len(results) == 0
