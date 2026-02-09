from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class StockInPlay:
    symbol: str
    last_price: float
    gap_pct: float
    rel_volume: float
    avg_volume: float
    atr: float
    premarket_volume: float
    catalyst: Optional[str]
    catalyst_confidence: float
    catalyst_unique: bool


@dataclass
class StrategySignal:
    symbol: str
    setup: str
    score: float
    entry: float
    stop: float
    target: float
    rr: float
    shares: int
    risk_per_share: float
    risk_dollars: float
    status: str
    reasons: List[str] = field(default_factory=list)
    invalidations: List[str] = field(default_factory=list)
    # Partial profit targets (Andrew Aziz's scaled exit strategy)
    target_t1: Optional[float] = None  # First target at 1R (sell 50%)
    target_t2: Optional[float] = None  # Second target at 2R (sell remaining)
    # Trend confirmation fields
    daily_trend: Optional[str] = None  # "bullish", "bearish", or "neutral"
    trend_strength: Optional[float] = None  # 0.0 to 1.0
    macd_confirmed: Optional[bool] = None  # Whether MACD confirms the trade direction


@dataclass
class ScanResult:
    stocks_in_play: List[StockInPlay]
    signals: Dict[str, List[StrategySignal]]
