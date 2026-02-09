from __future__ import annotations

"""
VWAP Trading Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7 - VWAP Trading:
"VWAP is my first line of defense and offense... The strategy is simple:
if price is above VWAP, I look for long opportunities. If below, I look for shorts."

Key Elements per Book:
1. VWAP as the "fair value" of the day
2. Strong stocks hold above VWAP, weak stocks trade below
3. First touch of VWAP often acts as support/resistance
4. Pullback entries: Wait for pullback to VWAP, enter on bounce/rejection
5. Extended entries: Price far from VWAP should return - mean reversion

Strategy Variants:
1. VWAP Pullback Long: Price above VWAP, pulls back, bounces off VWAP
2. VWAP Pullback Short: Price below VWAP, rallies, rejects at VWAP
3. VWAP Breakthrough: First break of VWAP with volume (trend change)
"""

from datetime import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from daytrade.indicators import vwap, ema
from daytrade.models import StrategySignal
from .base import StrategyAgent


class VWAPAgent(StrategyAgent):
    """
    VWAP Strategy - Faithful to Andrew Aziz's book.
    
    Implements multiple VWAP-based setups:
    1. Pullback to VWAP (buying dips in strong stocks, selling rallies in weak)
    2. Reclaim of VWAP (trend change signal)
    3. Holding above/below VWAP confirmation
    """
    name = "vwap"
    setup = "VWAP Reclaim"

    # Price proximity to VWAP (as % of VWAP)
    VWAP_TOUCH_TOLERANCE = 0.003  # 0.3%
    VWAP_EXTENDED_FACTOR = 0.015  # 1.5% away from VWAP = extended
    
    # Volume confirmation
    VOLUME_CONFIRM_MULTIPLIER = 1.2
    
    # Bars required for confirmation
    MIN_BARS_ABOVE_BELOW = 3  # At least 3 bars above/below for trend

    def __init__(
        self,
        avoid_premarket: bool = True,
        session_start: str = "09:45:00",
    ) -> None:
        self.avoid_premarket = avoid_premarket
        self.session_start = time.fromisoformat(session_start)

    def run(
        self, 
        stocks_in_play: pd.DataFrame, 
        intraday_data: Dict[str, pd.DataFrame]
    ) -> List[StrategySignal]:
        signals: List[StrategySignal] = []
        
        for symbol in stocks_in_play["symbol"].tolist():
            intraday = intraday_data.get(symbol, pd.DataFrame())
            if len(intraday) < 15:
                continue
            
            bars = intraday.reset_index(drop=True).copy()
            
            # Time filter
            last = bars.iloc[-1]
            current_time = last.get("date")
            if self.avoid_premarket and current_time is not None:
                if hasattr(current_time, 'time'):
                    bar_time = current_time.time()
                    if bar_time < self.session_start:
                        continue
            
            # Calculate VWAP
            bars["vwap"] = vwap(bars)
            
            # Check for VWAP Pullback Long
            pullback_long = self._check_vwap_pullback_long(symbol, bars)
            if pullback_long:
                signals.append(pullback_long)
            
            # Check for VWAP Pullback Short
            pullback_short = self._check_vwap_pullback_short(symbol, bars)
            if pullback_short:
                signals.append(pullback_short)
            
            # Check for VWAP Reclaim (trend change)
            reclaim_signal = self._check_vwap_reclaim(symbol, bars)
            if reclaim_signal:
                signals.append(reclaim_signal)
        
        return signals

    def _check_vwap_pullback_long(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        VWAP Pullback Long: Strong stock holding above VWAP, pulls back to touch, bounces.
        
        Per book: "When a strong stock pulls back to VWAP, it often finds support there.
        Enter when price bounces off VWAP with confirmation."
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        vwap_value = float(last["vwap"])
        current_close = float(last["close"])
        current_low = float(last["low"])
        prev_close = float(prev["close"])
        
        # Check if stock was trading above VWAP (strong stock)
        lookback = bars.iloc[-10:-1]
        bars_above_vwap = (lookback["close"] > lookback["vwap"]).sum()
        
        if bars_above_vwap < self.MIN_BARS_ABOVE_BELOW:
            return None  # Not a strong stock above VWAP
        
        # Check for pullback to VWAP touch
        touched_vwap = current_low <= vwap_value * (1 + self.VWAP_TOUCH_TOLERANCE)
        
        # Check for bounce (close above VWAP)
        bounced = current_close > vwap_value
        
        if not (touched_vwap and bounced):
            return None
        
        # Volume confirmation
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        volume_confirm = current_volume > avg_volume * 0.8  # At least 80% of average
        
        # Calculate close above VWAP (stronger = better)
        close_above_pct = (current_close - vwap_value) / vwap_value * 100
        
        # Entry and risk
        entry = float(current_close + 0.01)
        stop = float(vwap_value - vwap_value * 0.003)  # Just below VWAP
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        target_t2 = entry + 2.0 * risk
        
        # Score based on pattern quality
        score = 65.0
        score += min(15, bars_above_vwap * 1.5)  # Bonus for strength
        
        if volume_confirm:
            score += 5
        
        if close_above_pct > 0.3:
            score += 5  # Strong bounce
        
        reasons = [
            f"VWAP Pullback Long: Holding above VWAP ({bars_above_vwap}/10 bars)",
            f"Pulled back to VWAP (₹{vwap_value:.2f}) and bounced ✓",
            f"Close {close_above_pct:.2f}% above VWAP",
        ]
        
        if volume_confirm:
            reasons.append(f"Volume confirmation: {current_volume/avg_volume:.1f}x")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup="VWAP Pullback Long",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=2.0,
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _check_vwap_pullback_short(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        VWAP Pullback Short: Weak stock below VWAP, rallies to touch, rejects.
        
        Per book: "When a weak stock rallies to VWAP, it often finds resistance there.
        Short when price rejects at VWAP with confirmation."
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        vwap_value = float(last["vwap"])
        current_close = float(last["close"])
        current_high = float(last["high"])
        
        # Check if stock was trading below VWAP (weak stock)
        lookback = bars.iloc[-10:-1]
        bars_below_vwap = (lookback["close"] < lookback["vwap"]).sum()
        
        if bars_below_vwap < self.MIN_BARS_ABOVE_BELOW:
            return None
        
        # Check for rally to VWAP touch
        touched_vwap = current_high >= vwap_value * (1 - self.VWAP_TOUCH_TOLERANCE)
        
        # Check for rejection (close below VWAP)
        rejected = current_close < vwap_value
        
        if not (touched_vwap and rejected):
            return None
        
        # Volume confirmation
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        volume_confirm = current_volume > avg_volume * 0.8
        
        # Calculate close below VWAP
        close_below_pct = (vwap_value - current_close) / vwap_value * 100
        
        # Entry and risk
        entry = float(current_close - 0.01)
        stop = float(vwap_value + vwap_value * 0.003)
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        target_t2 = entry - 2.0 * risk
        
        # Score
        score = 65.0
        score += min(15, bars_below_vwap * 1.5)
        
        if volume_confirm:
            score += 5
        
        if close_below_pct > 0.3:
            score += 5
        
        reasons = [
            f"VWAP Pullback Short: Trading below VWAP ({bars_below_vwap}/10 bars)",
            f"Rallied to VWAP (₹{vwap_value:.2f}) and rejected ✓",
            f"Close {close_below_pct:.2f}% below VWAP",
        ]
        
        if volume_confirm:
            reasons.append(f"Volume confirmation: {current_volume/avg_volume:.1f}x")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup="VWAP Pullback Short",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=2.0,
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _check_vwap_reclaim(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        VWAP Reclaim: Price crosses back above/below VWAP with volume (trend change).
        
        Per book: "When a stock that was trading below VWAP suddenly reclaims it 
        with volume, it often signals a change in character."
        """
        last = bars.iloc[-1]
        
        vwap_value = float(last["vwap"])
        current_close = float(last["close"])
        
        # Check recent price action relative to VWAP
        lookback = bars.iloc[-6:-1]  # Last 5 bars before current
        
        # Count bars below/above VWAP
        bars_below = (lookback["close"] < lookback["vwap"]).sum()
        bars_above = (lookback["close"] > lookback["vwap"]).sum()
        
        # Volume confirmation (need surge on reclaim)
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        volume_surge = current_volume > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
        
        if not volume_surge:
            return None  # Need volume on reclaim
        
        # Bullish reclaim: Was below VWAP, now above
        if bars_below >= 4 and current_close > vwap_value:
            entry = float(current_close + 0.01)
            stop = float(vwap_value - vwap_value * 0.005)
            risk = entry - stop
            
            if risk <= 0:
                return None
            
            target_t1 = entry + 1.0 * risk
            target_t2 = entry + 2.0 * risk
            
            score = 70.0 + (current_volume / avg_volume - 1) * 10
            
            return StrategySignal(
                symbol=symbol,
                setup="VWAP Reclaim Long",
                score=min(100.0, float(score)),
                entry=entry,
                stop=stop,
                target=target_t2,
                target_t1=target_t1,
                target_t2=target_t2,
                rr=2.0,
                shares=0,
                risk_per_share=risk,
                risk_dollars=0.0,
                status="candidate",
                reasons=[
                    f"VWAP Reclaim: Was below, now above VWAP (₹{vwap_value:.2f})",
                    f"Volume surge: {current_volume/avg_volume:.1f}x average ✓",
                    "Potential trend change - character shift",
                    f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                ],
            )
        
        # Bearish breakdown: Was above VWAP, now below
        if bars_above >= 4 and current_close < vwap_value:
            entry = float(current_close - 0.01)
            stop = float(vwap_value + vwap_value * 0.005)
            risk = stop - entry
            
            if risk <= 0:
                return None
            
            target_t1 = entry - 1.0 * risk
            target_t2 = entry - 2.0 * risk
            
            score = 70.0 + (current_volume / avg_volume - 1) * 10
            
            return StrategySignal(
                symbol=symbol,
                setup="VWAP Breakdown Short",
                score=min(100.0, float(score)),
                entry=entry,
                stop=stop,
                target=target_t2,
                target_t1=target_t1,
                target_t2=target_t2,
                rr=2.0,
                shares=0,
                risk_per_share=risk,
                risk_dollars=0.0,
                status="candidate",
                reasons=[
                    f"VWAP Breakdown: Was above, now below VWAP (₹{vwap_value:.2f})",
                    f"Volume surge: {current_volume/avg_volume:.1f}x average ✓",
                    "Potential trend change - character shift",
                    f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                ],
            )
        
        return None
