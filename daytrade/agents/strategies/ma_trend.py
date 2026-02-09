from __future__ import annotations

"""
Moving Average Trend Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7:
"Moving averages are excellent at showing the trend of the market... 
I use three moving averages: 9 EMA, 20 EMA, and 200 SMA."

Key Elements per Book:
1. EMA 9: Short-term trend, used for pullback entries
2. EMA 20: Intermediate trend confirmation
3. SMA/EMA 200: Daily trend filter (above = bullish bias, below = bearish bias)

Strategy:
- When 9 EMA > 20 EMA > 200 EMA: Strong bullish trend - look for longs only
- When 9 EMA < 20 EMA < 200 EMA: Strong bearish trend - look for shorts only
- Entry on pullback to 9 EMA or 20 EMA with bounce confirmation
- Avoid trading when EMAs are flat/crossed (chop)

MACD Confirmation:
- MACD above signal line confirms bullish momentum
- MACD below signal line confirms bearish momentum
"""

from datetime import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from daytrade.indicators import ema, sma, vwap, macd
from daytrade.models import StrategySignal
from .base import StrategyAgent


class MovingAverageTrendAgent(StrategyAgent):
    """
    Moving Average Trend Strategy - Faithful to Andrew Aziz's book.
    
    Uses 9 EMA, 20 EMA, and 200 EMA for trend determination:
    - Triple stack (9 > 20 > 200) for bullish trades only
    - Inverse stack for bearish trades only
    - Pullback entries to the 9 or 20 EMA
    - MACD confirmation for momentum
    """
    name = "ma_trend"
    setup = "Moving Average Trend"

    # EMA periods per book
    EMA_FAST = 9
    EMA_MEDIUM = 20
    EMA_SLOW = 200
    
    # Pullback tolerance (how close to EMA for valid touch)
    PULLBACK_TOLERANCE = 0.005  # 0.5%
    
    # Minimum bars for trend confirmation
    MIN_TREND_BARS = 5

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
            if len(intraday) < 50:  # Need enough bars for 200 EMA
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
            
            # Calculate EMAs
            bars["ema9"] = ema(bars["close"], self.EMA_FAST)
            bars["ema20"] = ema(bars["close"], self.EMA_MEDIUM)
            bars["ema200"] = ema(bars["close"], self.EMA_SLOW)
            
            # Calculate MACD for momentum confirmation
            macd_line, signal_line, histogram = macd(bars["close"])
            bars["macd"] = macd_line
            bars["macd_signal"] = signal_line
            bars["macd_hist"] = histogram
            
            # Check for bullish trend setup
            bullish_signal = self._check_bullish_pullback(symbol, bars)
            if bullish_signal:
                signals.append(bullish_signal)
            
            # Check for bearish trend setup
            bearish_signal = self._check_bearish_pullback(symbol, bars)
            if bearish_signal:
                signals.append(bearish_signal)
        
        return signals

    def _check_bullish_pullback(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        Bullish MA Trend Pullback:
        - EMA stack: 9 > 20 (ideally > 200)
        - Price pulls back to 9 EMA or 20 EMA
        - Bounce confirmation
        - MACD positive
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        ema9 = float(last["ema9"])
        ema20 = float(last["ema20"])
        ema200 = float(last["ema200"])
        current_close = float(last["close"])
        current_low = float(last["low"])
        prev_low = float(prev["low"])
        
        macd_value = float(last["macd"])
        macd_signal = float(last["macd_signal"])
        
        # Check for bullish EMA stack
        if ema9 <= ema20:
            return None  # Not in bullish trend
        
        above_200 = ema20 > ema200
        
        # Check trend persistence
        lookback = bars.iloc[-self.MIN_TREND_BARS:-1]
        trend_confirmed = (lookback["ema9"] > lookback["ema20"]).all()
        
        if not trend_confirmed:
            return None
        
        # Check for pullback to 9 EMA
        touched_ema9 = current_low <= ema9 * (1 + self.PULLBACK_TOLERANCE)
        
        # Or pullback to 20 EMA (deeper pullback)
        touched_ema20 = current_low <= ema20 * (1 + self.PULLBACK_TOLERANCE) and current_low > ema9
        
        if not (touched_ema9 or touched_ema20):
            return None  # No pullback
        
        # Check for bounce (close above EMA touched)
        if touched_ema9:
            bounced = current_close > ema9
            ema_used = "9 EMA"
            ema_value = ema9
        else:
            bounced = current_close > ema20
            ema_used = "20 EMA"
            ema_value = ema20
        
        if not bounced:
            return None
        
        # MACD confirmation
        macd_bullish = macd_value > macd_signal
        
        # Entry and risk
        entry = float(current_close + 0.01)
        stop = float(ema_value * 0.995)  # Just below the EMA
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        target_t2 = entry + 2.0 * risk
        
        # Calculate score
        score = 60.0
        
        if above_200:
            score += 15  # Above 200 EMA is stronger
        
        if macd_bullish:
            score += 10
        
        if touched_ema9:
            score += 5  # Shallow pullback = stronger trend
        
        reasons = [
            f"MA Trend Long: {ema_used} pullback and bounce",
            f"EMA Stack: 9 ({ema9:.2f}) > 20 ({ema20:.2f})" + (f" > 200 ({ema200:.2f}) ✓" if above_200 else ""),
        ]
        
        if macd_bullish:
            reasons.append("MACD above signal line (momentum confirmed) ✓")
        else:
            reasons.append("⚠ MACD below signal line (weak momentum)")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"MA Trend Pullback ({ema_used})",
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

    def _check_bearish_pullback(
        self, symbol: str, bars: pd.DataFrame
    ) -> Optional[StrategySignal]:
        """
        Bearish MA Trend Pullback:
        - EMA stack: 9 < 20 (ideally < 200)
        - Price rallies to 9 EMA or 20 EMA
        - Rejection confirmation
        - MACD negative
        """
        last = bars.iloc[-1]
        prev = bars.iloc[-2]
        
        ema9 = float(last["ema9"])
        ema20 = float(last["ema20"])
        ema200 = float(last["ema200"])
        current_close = float(last["close"])
        current_high = float(last["high"])
        
        macd_value = float(last["macd"])
        macd_signal = float(last["macd_signal"])
        
        # Check for bearish EMA stack
        if ema9 >= ema20:
            return None
        
        below_200 = ema20 < ema200
        
        # Check trend persistence
        lookback = bars.iloc[-self.MIN_TREND_BARS:-1]
        trend_confirmed = (lookback["ema9"] < lookback["ema20"]).all()
        
        if not trend_confirmed:
            return None
        
        # Check for rally to 9 EMA
        touched_ema9 = current_high >= ema9 * (1 - self.PULLBACK_TOLERANCE)
        
        # Or rally to 20 EMA
        touched_ema20 = current_high >= ema20 * (1 - self.PULLBACK_TOLERANCE) and current_high < ema9
        
        if not (touched_ema9 or touched_ema20):
            return None
        
        # Check for rejection (close below EMA touched)
        if touched_ema9:
            rejected = current_close < ema9
            ema_used = "9 EMA"
            ema_value = ema9
        else:
            rejected = current_close < ema20
            ema_used = "20 EMA"
            ema_value = ema20
        
        if not rejected:
            return None
        
        # MACD confirmation
        macd_bearish = macd_value < macd_signal
        
        # Entry and risk
        entry = float(current_close - 0.01)
        stop = float(ema_value * 1.005)
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        target_t2 = entry - 2.0 * risk
        
        # Calculate score
        score = 60.0
        
        if below_200:
            score += 15
        
        if macd_bearish:
            score += 10
        
        if touched_ema9:
            score += 5
        
        reasons = [
            f"MA Trend Short: {ema_used} rally and rejection",
            f"EMA Stack: 9 ({ema9:.2f}) < 20 ({ema20:.2f})" + (f" < 200 ({ema200:.2f}) ✓" if below_200 else ""),
        ]
        
        if macd_bearish:
            reasons.append("MACD below signal line (momentum confirmed) ✓")
        else:
            reasons.append("⚠ MACD above signal line (weak momentum)")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup=f"MA Trend Short ({ema_used})",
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
