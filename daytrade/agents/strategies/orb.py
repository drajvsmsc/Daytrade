from __future__ import annotations

"""
Opening Range Breakout (ORB) Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7:
"The Opening Range Breakout is one of the simplest yet most effective strategies.
The opening range forms during the first 5-15 minutes of trading when there is the
most volatility and volume."

Key Elements per Book:
1. Opening Range: First 5, 10, or 15 minutes of trading
2. High and Low of this range become key levels for the day
3. Breakout above range high = long signal
4. Breakdown below range low = short signal
5. CRITICAL: Wait for consolidation AFTER range forms, then trade the breakout
6. Volume must confirm the breakout
7. Avoid trading if range is too wide (indicates indecision)
8. Best with stocks that have a catalyst/gap

Entry Rules:
- Wait for range to establish (first 5-15 min)
- Price should consolidate near the range boundary
- Enter on break with volume confirmation
- Stop at opposite end of opening range (or midpoint for tighter stop)

Target Rules:
- T1: 1R (risk:reward 1:1 for partial profits)
- T2: 2R or measured move (range height added to breakout point)
"""

from datetime import time, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from daytrade.indicators import opening_range, vwap
from daytrade.models import StrategySignal
from .base import StrategyAgent


class ORBAgent(StrategyAgent):
    """
    Opening Range Breakout Strategy - Faithful to Andrew Aziz's book.
    
    Features:
    1. Configurable opening range period (5, 10, or 15 minutes)
    2. Consolidation check before breakout
    3. Volume confirmation on breakout
    4. Range width validation (avoid too wide/volatile ranges)
    5. Measured move targets based on range height
    """
    name = "orb"
    setup = "ORB"

    # Volume requirements
    VOLUME_CONFIRM_MULTIPLIER = 1.2
    
    # Range validation
    MAX_RANGE_PCT = 5.0  # Skip if range is > 5% (too volatile/wide)
    
    # Consolidation check
    MIN_CONSOLIDATION_BARS = 2  # At least 2 bars of consolidation near level
    CONSOLIDATION_TOLERANCE = 0.003  # 0.3% of range high/low

    def __init__(
        self,
        minutes: int = 5,
        session_start: str = "09:15:00",
        orb_end_offset: int = 0,  # Minutes after session start when ORB ends
    ) -> None:
        self.minutes = minutes
        self.session_start = time.fromisoformat(session_start)
        # ORB ends after 'minutes' from session start
        self.orb_end_minutes = minutes

    @property
    def setup(self) -> str:
        return f"ORB {self.minutes}m"

    def run(
        self, 
        stocks_in_play: pd.DataFrame, 
        intraday_data: Dict[str, pd.DataFrame]
    ) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 10:
                continue
            
            bars = intraday.reset_index(drop=True).copy()
            
            # Calculate opening range
            or_high, or_low = opening_range(bars, self.minutes)
            
            if or_high is None or or_low is None:
                continue
            
            or_range = or_high - or_low
            if or_range <= 0:
                continue
            
            # Validate range is not too wide
            range_pct = or_range / or_low * 100
            if range_pct > self.MAX_RANGE_PCT:
                continue  # Too volatile, skip
            
            # Calculate VWAP for confluence (before getting last bar)
            bars["vwap"] = vwap(bars)
            
            # Get current bar info (after VWAP calculation)
            last = bars.iloc[-1]
            current_time = last.get("date")
            
            # Make sure we're past the opening range period
            if current_time is not None and hasattr(current_time, 'time'):
                bar_time = current_time.time()
                # ORB period ends at session_start + orb_end_minutes
                orb_end = time(
                    self.session_start.hour,
                    self.session_start.minute + self.orb_end_minutes,
                    0
                )
                if bar_time < orb_end:
                    continue  # Still in ORB formation period
            
            vwap_value = float(last["vwap"])
            
            # Check for long breakout
            long_signal = self._check_orb_breakout_long(
                symbol, bars, or_high, or_low, or_range, vwap_value
            )
            if long_signal:
                signals.append(long_signal)
            
            # Check for short breakdown
            short_signal = self._check_orb_breakdown_short(
                symbol, bars, or_high, or_low, or_range, vwap_value
            )
            if short_signal:
                signals.append(short_signal)
        
        return signals

    def _check_orb_breakout_long(
        self,
        symbol: str,
        bars: pd.DataFrame,
        or_high: float,
        or_low: float,
        or_range: float,
        vwap_value: float,
    ) -> Optional[StrategySignal]:
        """
        ORB Long Breakout: Price breaks above opening range high with volume.
        
        Per book: "Enter long when price breaks above the opening range high
        with volume confirmation. Stop at OR low or midpoint."
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        current_close = float(last["close"])
        prev_close = float(prev["close"])
        current_high = float(last["high"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        
        # Check for breakout above OR high
        if current_close <= or_high:
            return None
        
        # Check we weren't already above before (fresh breakout)
        if prev_close > or_high:
            return None  # Already broke out earlier
        
        # Volume confirmation
        volume_surge = current_volume > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
        
        # Check for consolidation before breakout (price was near OR high)
        lookback = bars.iloc[-5:-1]  # Last 4 bars before current
        consolidation = self._check_consolidation_near_level(lookback, or_high, "above")
        
        # VWAP confluence (breakout above OR high AND above VWAP is stronger)
        above_vwap = current_close > vwap_value
        
        # Entry and risk
        entry = float(current_close + 0.01)
        
        # Stop options:
        # 1. Below OR low (wider stop, safer)
        # 2. Below OR midpoint (tighter stop, more aggressive)
        or_mid = (or_high + or_low) / 2
        stop = float(or_low - 0.02)  # Use OR low for safety
        
        risk = entry - stop
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        # Measured move target (range height added to breakout)
        measured_move = entry + or_range
        target_t2 = max(entry + 2.0 * risk, measured_move)
        
        measured_rr = (measured_move - entry) / risk if risk > 0 else 2.0
        
        # Score calculation
        score = 65.0
        
        if volume_surge:
            score += 15
        
        if consolidation:
            score += 10  # Consolidation before breakout is textbook
        
        if above_vwap:
            score += 5
        
        reasons = [
            f"ORB {self.minutes}m Breakout: Above OR High (₹{or_high:.2f})",
            f"Opening Range: ₹{or_low:.2f} - ₹{or_high:.2f} ({or_range/or_low*100:.1f}%)",
        ]
        
        if volume_surge:
            reasons.append(f"Volume surge: {current_volume/avg_volume:.1f}x ✓")
        else:
            reasons.append(f"⚠ Volume: {current_volume/avg_volume:.1f}x (needs surge)")
        
        if consolidation:
            reasons.append("Consolidation before breakout ✓")
        
        if above_vwap:
            reasons.append(f"Above VWAP (₹{vwap_value:.2f}) confluence ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} (1R) | T2: ₹{target_t2:.2f} (Measured: {measured_rr:.1f}R)")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"ORB {self.minutes}m Long",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=max(2.0, measured_rr),
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _check_orb_breakdown_short(
        self,
        symbol: str,
        bars: pd.DataFrame,
        or_high: float,
        or_low: float,
        or_range: float,
        vwap_value: float,
    ) -> Optional[StrategySignal]:
        """
        ORB Short Breakdown: Price breaks below opening range low with volume.
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        current_close = float(last["close"])
        prev_close = float(prev["close"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        
        # Check for breakdown below OR low
        if current_close >= or_low:
            return None
        
        # Fresh breakdown check
        if prev_close < or_low:
            return None
        
        # Volume confirmation
        volume_surge = current_volume > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
        
        # Consolidation check
        lookback = bars.iloc[-5:-1]
        consolidation = self._check_consolidation_near_level(lookback, or_low, "below")
        
        # VWAP confluence
        below_vwap = current_close < vwap_value
        
        # Entry and risk
        entry = float(current_close - 0.01)
        stop = float(or_high + 0.02)
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        measured_move = entry - or_range
        target_t2 = min(entry - 2.0 * risk, measured_move)
        
        measured_rr = abs(entry - measured_move) / risk if risk > 0 else 2.0
        
        # Score
        score = 65.0
        if volume_surge:
            score += 15
        if consolidation:
            score += 10
        if below_vwap:
            score += 5
        
        reasons = [
            f"ORB {self.minutes}m Breakdown: Below OR Low (₹{or_low:.2f})",
            f"Opening Range: ₹{or_low:.2f} - ₹{or_high:.2f} ({or_range/or_low*100:.1f}%)",
        ]
        
        if volume_surge:
            reasons.append(f"Volume surge: {current_volume/avg_volume:.1f}x ✓")
        else:
            reasons.append(f"⚠ Volume: {current_volume/avg_volume:.1f}x (needs surge)")
        
        if consolidation:
            reasons.append("Consolidation before breakdown ✓")
        
        if below_vwap:
            reasons.append(f"Below VWAP (₹{vwap_value:.2f}) confluence ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f} (Measured: {measured_rr:.1f}R)")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"ORB {self.minutes}m Short",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=max(2.0, measured_rr),
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _check_consolidation_near_level(
        self, bars: pd.DataFrame, level: float, direction: str
    ) -> bool:
        """
        Check if price consolidated near a level before breaking.
        
        Per book: "The best ORB trades come after consolidation near the range boundary."
        """
        if len(bars) < self.MIN_CONSOLIDATION_BARS:
            return False
        
        tolerance = level * self.CONSOLIDATION_TOLERANCE
        
        near_level_count = 0
        for _, bar in bars.iterrows():
            if direction == "above":
                # For breakout, check if bars were hugging the high
                if abs(float(bar["high"]) - level) <= tolerance:
                    near_level_count += 1
            else:
                # For breakdown, check if bars were hugging the low
                if abs(float(bar["low"]) - level) <= tolerance:
                    near_level_count += 1
        
        return near_level_count >= self.MIN_CONSOLIDATION_BARS
