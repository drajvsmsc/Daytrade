from __future__ import annotations

"""
Reversal Trading Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7 - Reversal Trading:
"Reversal trading is my absolute favorite strategy... I look for stocks that have had
a significant move (up or down) and are now showing signs of exhaustion."

Key Elements per Book:
1. Significant prior move (exhaustion)
2. Candlestick reversal patterns: hammer, doji, shooting star, engulfing
3. Volume confirmation: high volume on the reversal candle
4. Key level confluence: near VWAP, support/resistance, or round numbers
5. Entry on break of reversal candle, stop at the extreme

Bottom Reversal (Long):
- Stock has dropped significantly (capitulation)
- Forms hammer/doji/bullish engulfing near a level
- Entry above the reversal candle's high
- Stop below the reversal candle's low

Top Reversal (Short):
- Stock has spiked significantly (euphoria)
- Forms shooting star/bearish engulfing near resistance
- Entry below the reversal candle's low
- Stop above the reversal candle's high
"""

from datetime import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from daytrade.indicators import vwap, atr
from daytrade.models import StrategySignal
from .base import StrategyAgent


class ReversalAgent(StrategyAgent):
    """
    Reversal Strategy - Faithful to Andrew Aziz's book.
    
    Detects exhaustion reversals using:
    1. Prior significant move (capitulation/euphoria)
    2. Candlestick patterns (hammer, doji, engulfing, shooting star)
    3. Volume confirmation
    4. Level confluence (VWAP, round numbers, prior levels)
    """
    name = "reversal"
    setup = "Reversal"

    # Minimum prior move for exhaustion (as % of price)
    MIN_PRIOR_MOVE_PCT = 2.0
    
    # Volume requirements
    VOLUME_SPIKE_MULTIPLIER = 1.5
    
    # Candle pattern thresholds
    DOJI_BODY_RATIO = 0.1  # Body < 10% of range
    HAMMER_WICK_RATIO = 2.0  # Lower wick >= 2x body
    ENGULFING_FACTOR = 1.2  # Engulfing candle body > 1.2x prior body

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
            
            # Calculate VWAP for level confluence
            bars["vwap"] = vwap(bars)
            
            # Check for bottom reversal (bullish)
            bottom_signal = self._check_bottom_reversal(symbol, bars)
            if bottom_signal:
                signals.append(bottom_signal)
            
            # Check for top reversal (bearish)
            top_signal = self._check_top_reversal(symbol, bars)
            if top_signal:
                signals.append(top_signal)
        
        return signals

    def _check_bottom_reversal(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        Bottom Reversal (Long) - Capitulation and recovery.
        
        Per book: Look for stocks that have dropped significantly,
        formed a reversal candle pattern, with volume confirmation.
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        # Check for prior downward move (capitulation)
        lookback = bars.iloc[-15:-1]  # Last 14 bars before current
        high_of_lookback = float(lookback["high"].max())
        low_of_lookback = float(lookback["low"].min())
        current_low = float(last["low"])
        
        # Downward move requirement
        down_move = high_of_lookback - current_low
        down_move_pct = down_move / high_of_lookback * 100 if high_of_lookback > 0 else 0
        
        if down_move_pct < self.MIN_PRIOR_MOVE_PCT:
            return None
        
        # Check if current bar is at or near the low
        is_at_low = current_low <= low_of_lookback * 1.005
        if not is_at_low:
            return None
        
        # Detect reversal candle pattern
        pattern = self._detect_bullish_pattern(last, prev)
        if pattern is None:
            return None
        
        pattern_name, confidence = pattern
        
        # Volume confirmation
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        volume_spike = current_volume > avg_volume * self.VOLUME_SPIKE_MULTIPLIER
        
        if not volume_spike:
            # Still allow signal but with lower score
            confidence *= 0.8
        
        # Check level confluence (VWAP, round numbers)
        vwap_value = float(last["vwap"])
        level_confluence = self._check_level_confluence(float(last["close"]), vwap_value)
        
        # Entry and risk management
        entry = float(last["high"] + 0.01)
        stop = float(last["low"] - 0.01)
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        target_t2 = entry + 2.0 * risk
        
        # Calculate score
        score = 60.0 + (confidence * 20)
        if volume_spike:
            score += 10
        if level_confluence:
            score += 5
        
        reasons = [
            f"Bottom Reversal: {pattern_name} pattern",
            f"Prior drop: {down_move_pct:.1f}% capitulation",
        ]
        
        if volume_spike:
            reasons.append(f"Volume spike: {current_volume/avg_volume:.1f}x ✓")
        
        if level_confluence:
            reasons.append(f"Near VWAP (₹{vwap_value:.2f}) confluence ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} (1R) | T2: ₹{target_t2:.2f} (2R)")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"Bottom Reversal - {pattern_name}",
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

    def _check_top_reversal(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        Top Reversal (Short) - Euphoria and exhaustion.
        
        Per book: Look for stocks that have spiked significantly,
        formed a reversal candle pattern, with volume confirmation.
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        # Check for prior upward move (euphoria)
        lookback = bars.iloc[-15:-1]
        high_of_lookback = float(lookback["high"].max())
        low_of_lookback = float(lookback["low"].min())
        current_high = float(last["high"])
        
        # Upward move requirement
        up_move = current_high - low_of_lookback
        up_move_pct = up_move / low_of_lookback * 100 if low_of_lookback > 0 else 0
        
        if up_move_pct < self.MIN_PRIOR_MOVE_PCT:
            return None
        
        # Check if current bar is at or near the high
        is_at_high = current_high >= high_of_lookback * 0.995
        if not is_at_high:
            return None
        
        # Detect reversal candle pattern
        pattern = self._detect_bearish_pattern(last, prev)
        if pattern is None:
            return None
        
        pattern_name, confidence = pattern
        
        # Volume confirmation
        avg_volume = float(bars["volume"].mean())
        current_volume = float(last["volume"])
        volume_spike = current_volume > avg_volume * self.VOLUME_SPIKE_MULTIPLIER
        
        if not volume_spike:
            confidence *= 0.8
        
        # Check level confluence
        vwap_value = float(last["vwap"])
        level_confluence = self._check_level_confluence(float(last["close"]), vwap_value)
        
        # Entry and risk management
        entry = float(last["low"] - 0.01)
        stop = float(last["high"] + 0.01)
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        target_t2 = entry - 2.0 * risk
        
        # Calculate score
        score = 60.0 + (confidence * 20)
        if volume_spike:
            score += 10
        if level_confluence:
            score += 5
        
        reasons = [
            f"Top Reversal: {pattern_name} pattern",
            f"Prior spike: {up_move_pct:.1f}% euphoria",
        ]
        
        if volume_spike:
            reasons.append(f"Volume spike: {current_volume/avg_volume:.1f}x ✓")
        
        if level_confluence:
            reasons.append(f"Near VWAP (₹{vwap_value:.2f}) confluence ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} (1R) | T2: ₹{target_t2:.2f} (2R)")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"Top Reversal - {pattern_name}",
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

    def _detect_bullish_pattern(
        self, last: pd.Series, prev: pd.Series
    ) -> Optional[Tuple[str, float]]:
        """
        Detect bullish reversal candlestick patterns.
        Returns: (pattern_name, confidence) or None
        """
        last_open = float(last["open"])
        last_close = float(last["close"])
        last_high = float(last["high"])
        last_low = float(last["low"])
        
        last_range = last_high - last_low
        if last_range == 0:
            return None
        
        last_body = abs(last_close - last_open)
        body_ratio = last_body / last_range
        
        upper_wick = last_high - max(last_open, last_close)
        lower_wick = min(last_open, last_close) - last_low
        
        is_bullish = last_close > last_open
        
        # Hammer: Long lower wick, small body, little upper wick
        if lower_wick >= last_body * self.HAMMER_WICK_RATIO and upper_wick < last_body:
            return ("Hammer", 0.9 if is_bullish else 0.7)
        
        # Doji: Very small body relative to range
        if body_ratio < self.DOJI_BODY_RATIO:
            return ("Doji", 0.6)
        
        # Bullish Engulfing: Current candle body engulfs previous candle
        prev_open = float(prev["open"])
        prev_close = float(prev["close"])
        prev_body = abs(prev_close - prev_open)
        
        if (is_bullish and 
            last_body > prev_body * self.ENGULFING_FACTOR and
            prev_close < prev_open and  # Previous was bearish
            last_open < prev_close and  # Opens below prev close
            last_close > prev_open):  # Closes above prev open
            return ("Bullish Engulfing", 0.95)
        
        # Strong bullish candle after selling (basic reversal bar)
        if is_bullish and last_body > last_range * 0.5:
            return ("Bullish Reversal Bar", 0.5)
        
        return None

    def _detect_bearish_pattern(
        self, last: pd.Series, prev: pd.Series
    ) -> Optional[Tuple[str, float]]:
        """
        Detect bearish reversal candlestick patterns.
        Returns: (pattern_name, confidence) or None
        """
        last_open = float(last["open"])
        last_close = float(last["close"])
        last_high = float(last["high"])
        last_low = float(last["low"])
        
        last_range = last_high - last_low
        if last_range == 0:
            return None
        
        last_body = abs(last_close - last_open)
        body_ratio = last_body / last_range
        
        upper_wick = last_high - max(last_open, last_close)
        lower_wick = min(last_open, last_close) - last_low
        
        is_bearish = last_close < last_open
        
        # Shooting Star: Long upper wick, small body, little lower wick
        if upper_wick >= last_body * self.HAMMER_WICK_RATIO and lower_wick < last_body:
            return ("Shooting Star", 0.9 if is_bearish else 0.7)
        
        # Doji: Very small body
        if body_ratio < self.DOJI_BODY_RATIO:
            return ("Doji", 0.6)
        
        # Bearish Engulfing
        prev_open = float(prev["open"])
        prev_close = float(prev["close"])
        prev_body = abs(prev_close - prev_open)
        
        if (is_bearish and 
            last_body > prev_body * self.ENGULFING_FACTOR and
            prev_close > prev_open and  # Previous was bullish
            last_open > prev_close and  # Opens above prev close
            last_close < prev_open):  # Closes below prev open
            return ("Bearish Engulfing", 0.95)
        
        # Strong bearish candle after buying
        if is_bearish and last_body > last_range * 0.5:
            return ("Bearish Reversal Bar", 0.5)
        
        return None

    def _check_level_confluence(self, price: float, vwap_value: float) -> bool:
        """Check if price is near a key level (VWAP, round numbers)."""
        # Near VWAP (within 0.5%)
        near_vwap = abs(price - vwap_value) / vwap_value < 0.005
        
        # Near round number (within 0.3%)
        round_number = round(price / 10) * 10  # Round to nearest 10
        near_round = abs(price - round_number) / price < 0.003
        
        return near_vwap or near_round
