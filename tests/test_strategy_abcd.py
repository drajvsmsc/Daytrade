import pandas as pd

from daytrade.agents.strategies.abcd import ABCDAgent


def make_intraday():
    rows = []
    price = 10.0
    # Build A-B impulse
    for i in range(10):
        open_p = price
        close = price + 0.2
        high = close + 0.1
        low = open_p - 0.1
        rows.append({"date": i, "open": open_p, "high": high, "low": low, "close": close, "volume": 10000})
        price = close
    # Pullback C
    for i in range(5):
        open_p = price
        close = price - 0.15
        high = open_p + 0.05
        low = close - 0.05
        rows.append({"date": 10 + i, "open": open_p, "high": high, "low": low, "close": close, "volume": 8000})
        price = close
    # Breakout D
    for i in range(5):
        open_p = price
        close = price + 0.25
        high = close + 0.1
        low = open_p - 0.05
        rows.append({"date": 15 + i, "open": open_p, "high": high, "low": low, "close": close, "volume": 12000})
        price = close
    return pd.DataFrame(rows)


def test_abcd_detects_setup():
    agent = ABCDAgent()
    intraday = make_intraday()
    stocks = pd.DataFrame([{"symbol": "TEST"}])
    signals = agent.run(stocks, {"TEST": intraday})
    assert signals, "Expected ABCD signal"
