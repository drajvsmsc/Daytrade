import asyncio
from pathlib import Path

import pandas as pd

from daytrade.agents.base import AgentContext
from daytrade.agents.universe import UniverseAgent
from daytrade.config import Config


def make_daily():
    dates = pd.date_range(end="2026-02-06", periods=30, freq="D")
    data = {
        "date": dates,
        "open": [10 + i * 0.1 for i in range(30)],
        "high": [10 + i * 0.1 + 0.5 for i in range(30)],
        "low": [10 + i * 0.1 - 0.5 for i in range(30)],
        "close": [10 + i * 0.1 + 0.2 for i in range(30)],
        "volume": [1_000_000 for _ in range(30)],
    }
    return pd.DataFrame(data)


def make_intraday():
    dates = pd.date_range(end="2026-02-06 10:30", periods=20, freq="5min")
    data = {
        "date": dates,
        "open": [12 + i * 0.05 for i in range(20)],
        "high": [12 + i * 0.05 + 0.1 for i in range(20)],
        "low": [12 + i * 0.05 - 0.1 for i in range(20)],
        "close": [12 + i * 0.05 + 0.05 for i in range(20)],
        "volume": [100_000 for _ in range(20)],
    }
    return pd.DataFrame(data)


def test_universe_filters():
    config = Config(raw={
        "filters": {
            "min_price": 2,
            "max_price": 1000,
            "min_avg_volume": 100000,
            "min_atr": 0.2,
            "min_rel_volume": 1.0,
            "min_gap_pct": 0,
        },
        "market": {"premarket_end": "09:30:00"},
    }, path=Path("/tmp"))

    ctx = AgentContext(config=config)
    ctx.put("symbols", ["TEST"])
    ctx.put("daily_data", {"TEST": make_daily()})
    ctx.put("intraday_data", {"TEST": make_intraday()})

    agent = UniverseAgent()
    ctx = asyncio.run(agent.run(ctx))
    base = ctx.get("stocks_in_play_base")
    assert not base.empty
