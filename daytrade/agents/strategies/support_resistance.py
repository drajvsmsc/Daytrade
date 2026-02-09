from __future__ import annotations

"""
Support/Resistance Trading Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7:
"Support and resistance are among the most important concepts in technical analysis.
These levels are where traders have previously taken positions and will defend them."

Key Levels per Book:
1. Previous Day High (PDH) / Previous Day Low (PDL) - Critical intraday levels
2. Previous Close (PC) - Reference for gap plays
3. Pre-Market High/Low - Important if there was pre-market activity
4. Whole/Half Dollar Levels - Psychological round numbers  
5. VWAP - Intraday fair value
6. Moving Averages - 9, 20 EMA on intraday

Strategy:
- Support Bounce: Price tests support level, shows rejection, enter long
- Resistance Rejection: Price tests resistance, fails, enter short
- Level Breakout: Price breaks key level with volume, trade continuation

The key is WAITING for the test and reaction, not anticipating.
"""

from datetime import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from daytrade.indicators import vwap, support_resistance_levels, ema
from daytrade.models import StrategySignal
from .base import StrategyAgent


class SupportResistanceAgent(StrategyAgent):
    """
    Support/Resistance Strategy - Faithful to Andrew Aziz's book.
    
    Detects trades at key levels:
    1. Previous Day High/Low (PDH/PDL)
    2. Previous Close (gap reference)
    3. Intraday swing levels
    4. Round/psychologically important numbers
    """
    name = "support_resistance"
    setup = "Support/Resistance"

    # Level proximity tolerance (dynamic based on ATR)
    LEVEL_TOLERANCE_ATR_FACTOR = 0.5
    LEVEL_TOLERANCE_PCT = 0.003  # Fallback 0.3%
    
    # Volume confirmation
    VOLUME_CONFIRM_MULTIPLIER = 1.2
    
    # Round number intervals to check
    ROUND_NUMBER_INTERVALS = [10, 50, 100, 500]  # Check multiples of these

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
            if len(intraday) < 20:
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
            
            # Get PDH/PDL from stocks_in_play data
            sip_row = stocks_in_play[stocks_in_play["symbol"] == symbol]
            pdh, pdl, prev_close = self._get_prev_day_levels(sip_row, bars)
            
            # Calculate intraday levels
            intraday_support, intraday_resistance = support_resistance_levels(
                bars, lookback=min(30, len(bars) - 1)
            )
            
            # Collect all key levels
            levels = self._collect_key_levels(
                bars, pdh, pdl, prev_close, 
                intraday_support, intraday_resistance
            )
            
            # Check for support bounce
            support_signal = self._check_support_bounce(symbol, bars, levels)
            if support_signal:
                signals.append(support_signal)
            
            # Check for resistance rejection
            resistance_signal = self._check_resistance_rejection(symbol, bars, levels)
            if resistance_signal:
                signals.append(resistance_signal)
            
            # Check for level breakout
            breakout_signal = self._check_level_breakout(symbol, bars, levels, pdh, pdl)
            if breakout_signal:
                signals.append(breakout_signal)
        
        return signals

    def _get_prev_day_levels(
        self, sip_row: pd.DataFrame, bars: pd.DataFrame
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Extract previous day high, low, and close from available data."""
        pdh = None
        pdl = None
        prev_close = None
        
        if not sip_row.empty:
            row = sip_row.iloc[0]
            
            # Try to get prev_close from gap_pct and last_price
            last_price = float(row.get("last_price", 0))
            gap_pct = float(row.get("gap_pct", 0))
            
            if gap_pct != 0 and last_price > 0:
                prev_close = last_price / (1 + gap_pct / 100)
            
            # PDH/PDL might be in stocks_in_play data
            if "prev_day_high" in row:
                pdh = float(row["prev_day_high"]) if row["prev_day_high"] else None
            if "prev_day_low" in row:
                pdl = float(row["prev_day_low"]) if row["prev_day_low"] else None
        
        # If PDH/PDL not available, use intraday extremes as approximation
        if pdh is None:
            pdh = float(bars["high"].max())
        if pdl is None:
            pdl = float(bars["low"].min())
        
        return pdh, pdl, prev_close

    def _collect_key_levels(
        self,
        bars: pd.DataFrame,
        pdh: Optional[float],
        pdl: Optional[float],
        prev_close: Optional[float],
        intraday_support: Optional[float],
        intraday_resistance: Optional[float],
    ) -> Dict[str, List[Tuple[float, str]]]:
        """
        Collect all key support and resistance levels.
        Returns dict with 'support' and 'resistance' lists of (price, name) tuples.
        """
        current_price = float(bars.iloc[-1]["close"])
        
        support_levels: List[Tuple[float, str]] = []
        resistance_levels: List[Tuple[float, str]] = []
        
        # PDH/PDL
        if pdh and pdh > current_price:
            resistance_levels.append((pdh, "PDH"))
        elif pdh and pdh < current_price:
            support_levels.append((pdh, "PDH"))
        
        if pdl and pdl < current_price:
            support_levels.append((pdl, "PDL"))
        elif pdl and pdl > current_price:
            resistance_levels.append((pdl, "PDL"))
        
        # Previous close
        if prev_close:
            if prev_close < current_price:
                support_levels.append((prev_close, "Prev Close"))
            else:
                resistance_levels.append((prev_close, "Prev Close"))
        
        # Intraday levels
        if intraday_support and intraday_support < current_price:
            support_levels.append((intraday_support, "Intraday Support"))
        
        if intraday_resistance and intraday_resistance > current_price:
            resistance_levels.append((intraday_resistance, "Intraday Resistance"))
        
        # Round numbers
        round_levels = self._find_round_numbers(current_price)
        for level in round_levels:
            if level < current_price * 0.99:  # Below current price
                support_levels.append((level, "Round Number"))
            elif level > current_price * 1.01:  # Above current price
                resistance_levels.append((level, "Round Number"))
        
        # Sort by proximity to current price
        support_levels.sort(key=lambda x: current_price - x[0])  # Nearest support first
        resistance_levels.sort(key=lambda x: x[0] - current_price)  # Nearest resistance first
        
        return {
            "support": support_levels[:3],  # Top 3 nearest
            "resistance": resistance_levels[:3],
        }

    def _find_round_numbers(self, price: float) -> List[float]:
        """Find psychologically important round numbers near the price."""
        levels = []
        
        for interval in self.ROUND_NUMBER_INTERVALS:
            # If price is much larger than interval, it's a relevant level
            if price / interval >= 1:
                lower_round = (price // interval) * interval
                upper_round = lower_round + interval
                
                if abs(price - lower_round) / price < 0.03:  # Within 3%
                    levels.append(lower_round)
                if abs(price - upper_round) / price < 0.03:
                    levels.append(upper_round)
        
        return list(set(levels))  # Remove duplicates

    def _check_support_bounce(
        self, symbol: str, bars: pd.DataFrame, levels: Dict
    ) -> Optional[StrategySignal]:
        """
        Support Bounce: Price tests support level, shows rejection, enter long.
        
        Per book: "Wait for the test and the reaction. Don't anticipate."
        """
        if not levels["support"]:
            return None
        
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        current_low = float(last["low"])
        current_close = float(last["close"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        
        # Find if we're testing a support level
        for level_price, level_name in levels["support"]:
            tolerance = level_price * self.LEVEL_TOLERANCE_PCT
            
            # Check if bar touched/tested the level
            tested = current_low <= level_price + tolerance and current_low >= level_price - tolerance
            
            # Check for bounce (close above level)
            bounced = current_close > level_price
            
            if tested and bounced:
                # Volume confirmation
                volume_confirm = current_volume > avg_volume * 0.8
                
                # Calculate bullish tail/wick (rejection of lower prices)
                body_low = min(float(last["open"]), current_close)
                lower_wick = body_low - current_low
                candle_range = float(last["high"]) - current_low
                wick_ratio = lower_wick / candle_range if candle_range > 0 else 0
                
                # Strong bounce has significant lower wick
                strong_bounce = wick_ratio > 0.3
                
                # Entry and risk
                entry = float(current_close + 0.01)
                stop = float(level_price - tolerance - 0.01)
                risk = entry - stop
                
                if risk <= 0:
                    continue
                
                target_t1 = entry + 1.0 * risk
                target_t2 = entry + 2.0 * risk
                
                # Score
                score = 60.0
                if level_name in ["PDL", "PDH"]:
                    score += 10  # Major levels get bonus
                if volume_confirm:
                    score += 5
                if strong_bounce:
                    score += 10
                
                return StrategySignal(
                    symbol=symbol,
                    setup=f"Support Bounce ({level_name})",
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
                        f"Tested {level_name} at ₹{level_price:.2f}",
                        f"Bounce confirmed: Close above level ✓",
                        f"Lower wick: {wick_ratio*100:.0f}% of candle" + (" (strong rejection)" if strong_bounce else ""),
                        f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                    ],
                )
        
        return None

    def _check_resistance_rejection(
        self, symbol: str, bars: pd.DataFrame, levels: Dict
    ) -> Optional[StrategySignal]:
        """
        Resistance Rejection: Price tests resistance level, fails, enter short.
        """
        if not levels["resistance"]:
            return None
        
        last = bars.iloc[-1]
        
        current_high = float(last["high"])
        current_close = float(last["close"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        
        for level_price, level_name in levels["resistance"]:
            tolerance = level_price * self.LEVEL_TOLERANCE_PCT
            
            # Check if bar tested the level
            tested = current_high >= level_price - tolerance and current_high <= level_price + tolerance
            
            # Check for rejection (close below level)
            rejected = current_close < level_price
            
            if tested and rejected:
                volume_confirm = current_volume > avg_volume * 0.8
                
                # Calculate upper wick (rejection of higher prices)
                body_high = max(float(last["open"]), current_close)
                upper_wick = current_high - body_high
                candle_range = current_high - float(last["low"])
                wick_ratio = upper_wick / candle_range if candle_range > 0 else 0
                
                strong_rejection = wick_ratio > 0.3
                
                # Entry and risk
                entry = float(current_close - 0.01)
                stop = float(level_price + tolerance + 0.01)
                risk = stop - entry
                
                if risk <= 0:
                    continue
                
                target_t1 = entry - 1.0 * risk
                target_t2 = entry - 2.0 * risk
                
                # Score
                score = 60.0
                if level_name in ["PDL", "PDH"]:
                    score += 10
                if volume_confirm:
                    score += 5
                if strong_rejection:
                    score += 10
                
                return StrategySignal(
                    symbol=symbol,
                    setup=f"Resistance Rejection ({level_name})",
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
                        f"Tested {level_name} at ₹{level_price:.2f}",
                        f"Rejection confirmed: Close below level ✓",
                        f"Upper wick: {wick_ratio*100:.0f}% of candle" + (" (strong rejection)" if strong_rejection else ""),
                        f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                    ],
                )
        
        return None

    def _check_level_breakout(
        self, symbol: str, bars: pd.DataFrame, levels: Dict,
        pdh: Optional[float], pdl: Optional[float]
    ) -> Optional[StrategySignal]:
        """
        Level Breakout: Price breaks key level (PDH/PDL) with volume.
        
        Particularly powerful on break of previous day high/low.
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        current_close = float(last["close"])
        prev_close = float(prev["close"])
        
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        
        # PDH Breakout (bullish)
        if pdh and prev_close < pdh and current_close > pdh:
            volume_surge = current_volume > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
            
            if not volume_surge:
                return None  # Need volume on breakout
            
            entry = float(current_close + 0.01)
            stop = float(pdh - pdh * 0.005)  # Below PDH
            risk = entry - stop
            
            if risk <= 0:
                return None
            
            target_t1 = entry + 1.0 * risk
            target_t2 = entry + 2.0 * risk
            
            return StrategySignal(
                symbol=symbol,
                setup="PDH Breakout",
                score=80.0,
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
                    f"Breaking above Previous Day High (₹{pdh:.2f}) ✓",
                    f"Volume surge: {current_volume/avg_volume:.1f}x average ✓",
                    "Strong momentum continuation signal",
                    f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                ],
            )
        
        # PDL Breakdown (bearish)
        if pdl and prev_close > pdl and current_close < pdl:
            volume_surge = current_volume > avg_volume * self.VOLUME_CONFIRM_MULTIPLIER
            
            if not volume_surge:
                return None
            
            entry = float(current_close - 0.01)
            stop = float(pdl + pdl * 0.005)
            risk = stop - entry
            
            if risk <= 0:
                return None
            
            target_t1 = entry - 1.0 * risk
            target_t2 = entry - 2.0 * risk
            
            return StrategySignal(
                symbol=symbol,
                setup="PDL Breakdown",
                score=80.0,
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
                    f"Breaking below Previous Day Low (₹{pdl:.2f}) ✓",
                    f"Volume surge: {current_volume/avg_volume:.1f}x average ✓",
                    "Strong momentum continuation signal (short)",
                    f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}",
                ],
            )
        
        return None
