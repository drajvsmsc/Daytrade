from __future__ import annotations

"""
VWAP False Breakout Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7:
"VWAP is often tested multiple times throughout the day. When traders attempt to push
price through VWAP but fail, they get trapped. These false breakouts often lead to
strong moves in the opposite direction."

Key Elements per Book:
1. VWAP acts as the day's "fair value" - magnetic quality
2. First test of VWAP often holds, subsequent tests may break
3. False breakout = price pushes through VWAP but fails to hold
4. Trapped traders create momentum in opposite direction
5. Volume should be present on the failed attempt

False Bull Breakout (Short Setup):
- Price was below VWAP
- Bulls push price above VWAP  
- Price fails to hold and closes back below VWAP
- Bulls are trapped - short entry

False Bear Breakdown (Long Setup):
- Price was above VWAP
- Bears push price below VWAP
- Price fails to hold and closes back above VWAP
- Bears are trapped - long entry

Entry: On the failure candle close
Stop: Beyond the failed breakout extreme
Target: 2R or next key level
"""

from datetime import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from daytrade.indicators import vwap
from daytrade.models import StrategySignal
from .base import StrategyAgent


class VWAPFalseBreakoutAgent(StrategyAgent):
    """
    VWAP False Breakout Strategy - Faithful to Andrew Aziz's book.
    
    Detects failed attempts to break VWAP:
    1. False bull breakout above VWAP (short setup)
    2. False bear breakdown below VWAP (long setup)
    
    Key improvements:
    1. Proper prior position check (was below/above VWAP)
    2. Clear breakout and failure detection
    3. Volume confirmation
    4. Trapped trader analysis
    5. First test vs subsequent tests differentiation
    """
    name = "vwap_false_breakout"
    setup = "VWAP False Breakout"

    # Volume requirements
    VOLUME_CONFIRM_MULTIPLIER = 1.0  # At least average volume
    
    # Minimum penetration for valid breakout attempt
    MIN_PENETRATION_PCT = 0.002  # 0.2% through VWAP
    
    # Time filter (false breakouts work better mid-day, not at open)
    SAFE_START = time(10, 0, 0)  # Avoid first 30 min

    def __init__(
        self,
        avoid_early_trades: bool = True,
    ) -> None:
        self.avoid_early_trades = avoid_early_trades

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
            
            if self.avoid_early_trades and current_time is not None:
                if hasattr(current_time, 'time'):
                    bar_time = current_time.time()
                    if bar_time < self.SAFE_START:
                        continue
            
            # Calculate VWAP
            bars["vwap"] = vwap(bars)
            
            # Check for False Bull Breakout (Short)
            false_bull = self._check_false_bull_breakout(symbol, bars)
            if false_bull:
                signals.append(false_bull)
            
            # Check for False Bear Breakdown (Long)
            false_bear = self._check_false_bear_breakdown(symbol, bars)
            if false_bear:
                signals.append(false_bear)
        
        return signals

    def _check_false_bull_breakout(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        False Bull Breakout: Price broke above VWAP but failed to hold.
        
        Per book: "Bulls pushed above VWAP but couldn't hold. They're now trapped
        and will be forced to sell, adding to selling pressure."
        """
        if len(bars) < 5:
            return None
        
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        prev2 = bars.iloc[-3]
        prev3 = bars.iloc[-4]
        
        vwap_current = float(last["vwap"])
        current_close = float(last["close"])
        current_high = float(last["high"])
        
        # Volume analysis
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        prev_volume = float(prev["volume"])
        
        # Check prior position: Was below VWAP before breakout
        # Look at bars before the breakout attempt
        prior_bars = bars.iloc[-6:-3]
        prior_below_vwap = (prior_bars["close"] < prior_bars["vwap"]).sum() >= 2
        
        if not prior_below_vwap:
            return None  # Wasn't in a "below VWAP" position
        
        # Check for breakout attempt: Recent bar(s) pushed above VWAP
        breakout_high = float(prev["high"])
        prev_vwap = float(prev["vwap"])
        
        # The breakout attempt
        pushed_above = breakout_high > prev_vwap * (1 + self.MIN_PENETRATION_PCT)
        
        if not pushed_above:
            return None  # No breakout attempt
        
        # Check for failure: Current bar closed back below VWAP
        failed = current_close < vwap_current
        
        if not failed:
            return None  # Breakout holding, not a false breakout
        
        # Calculate the "trap" - how far above VWAP did bulls push?
        max_above_vwap = breakout_high - prev_vwap
        trap_pct = max_above_vwap / prev_vwap * 100
        
        # Volume confirmation
        # Should have volume on the failed attempt
        volume_ok = (current_volume + prev_volume) / 2 > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
        
        # Entry and risk
        entry = float(current_close - 0.01)
        stop = float(breakout_high + 0.02)  # Above the failed breakout high
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        target_t2 = entry - 2.0 * risk
        
        # How many VWAP tests so far today?
        vwap_tests = self._count_vwap_tests(bars, "above")
        
        # Score calculation
        score = 65.0
        
        if volume_ok:
            score += 10
        
        if trap_pct > 0.5:
            score += 5  # Bigger trap = more trapped bulls
        
        if vwap_tests >= 2:
            score += 5  # Multiple tests often break
        
        reasons = [
            f"VWAP False Bull Breakout: Pushed above VWAP but failed",
            f"VWAP: ₹{vwap_current:.2f}",
            f"Breakout high: ₹{breakout_high:.2f} (+{trap_pct:.2f}% above VWAP)",
            f"Now trading BELOW VWAP - bulls trapped!",
        ]
        
        if volume_ok:
            reasons.append(f"Volume confirmation ✓")
        
        reasons.append(f"VWAP test #{vwap_tests} today")
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup="VWAP False Bull Breakout",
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

    def _check_false_bear_breakdown(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        False Bear Breakdown: Price broke below VWAP but failed to hold.
        
        Per book: "Bears pushed below VWAP but couldn't hold. They're now trapped
        and will be forced to cover, adding to buying pressure."
        """
        if len(bars) < 5:
            return None
        
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        vwap_current = float(last["vwap"])
        current_close = float(last["close"])
        current_low = float(last["low"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        prev_volume = float(prev["volume"])
        
        # Check prior position: Was above VWAP before breakdown
        prior_bars = bars.iloc[-6:-3]
        prior_above_vwap = (prior_bars["close"] > prior_bars["vwap"]).sum() >= 2
        
        if not prior_above_vwap:
            return None
        
        # Check for breakdown attempt: Recent bar(s) pushed below VWAP
        breakdown_low = float(prev["low"])
        prev_vwap = float(prev["vwap"])
        
        pushed_below = breakdown_low < prev_vwap * (1 - self.MIN_PENETRATION_PCT)
        
        if not pushed_below:
            return None
        
        # Check for failure: Current bar closed back above VWAP
        failed = current_close > vwap_current
        
        if not failed:
            return None
        
        # Calculate the "trap"
        max_below_vwap = prev_vwap - breakdown_low
        trap_pct = max_below_vwap / prev_vwap * 100
        
        # Volume confirmation
        volume_ok = (current_volume + prev_volume) / 2 > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
        
        # Entry and risk
        entry = float(current_close + 0.01)
        stop = float(breakdown_low - 0.02)
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        target_t2 = entry + 2.0 * risk
        
        # VWAP test count
        vwap_tests = self._count_vwap_tests(bars, "below")
        
        # Score calculation
        score = 65.0
        
        if volume_ok:
            score += 10
        
        if trap_pct > 0.5:
            score += 5
        
        if vwap_tests >= 2:
            score += 5
        
        reasons = [
            f"VWAP False Bear Breakdown: Pushed below VWAP but failed",
            f"VWAP: ₹{vwap_current:.2f}",
            f"Breakdown low: ₹{breakdown_low:.2f} (-{trap_pct:.2f}% below VWAP)",
            f"Now trading ABOVE VWAP - bears trapped!",
        ]
        
        if volume_ok:
            reasons.append(f"Volume confirmation ✓")
        
        reasons.append(f"VWAP test #{vwap_tests} today")
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup="VWAP False Bear Breakdown",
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

    def _count_vwap_tests(self, bars: pd.DataFrame, direction: str) -> int:
        """
        Count how many times VWAP has been tested from a given direction.
        
        Per book: "The first test of VWAP often holds. Subsequent tests 
        may break through or lead to stronger reactions."
        """
        test_count = 0
        was_crossing = False
        
        for i in range(1, len(bars)):
            bar = bars.iloc[i]
            prev_bar = bars.iloc[i-1]
            
            vwap_val = float(bar["vwap"])
            
            if direction == "above":
                # Test from below: price was below, touched/crossed above
                if float(prev_bar["close"]) < float(prev_bar["vwap"]):
                    if float(bar["high"]) >= vwap_val:
                        if not was_crossing:
                            test_count += 1
                            was_crossing = True
                else:
                    was_crossing = False
            else:
                # Test from above: price was above, touched/crossed below
                if float(prev_bar["close"]) > float(prev_bar["vwap"]):
                    if float(bar["low"]) <= vwap_val:
                        if not was_crossing:
                            test_count += 1
                            was_crossing = True
                else:
                    was_crossing = False
        
        return test_count
