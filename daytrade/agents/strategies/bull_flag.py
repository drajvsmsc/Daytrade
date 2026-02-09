from __future__ import annotations

from datetime import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from daytrade.models import StrategySignal
from .base import StrategyAgent


class BullFlagAgent(StrategyAgent):
    """
    Bull Flag Pattern Strategy - Faithful to Andrew Aziz's "How to Day Trade for a Living"
    
    The Bull Flag is a continuation pattern consisting of:
    - POLE: Sharp impulse move up with large candles and high volume
    - FLAG: Tight consolidation with small sideways candles and decreasing volume
    - BREAKOUT: Price breaks above flag high on heavy volume
    
    Key improvements over rigid implementation:
    1. Dynamic pole detection using momentum and volatility analysis
    2. Dynamic flag detection finding consolidation zones after impulse
    3. Variable flag duration (5-30+ bars, not fixed)
    4. Volume confirmation: High on pole, decreasing in flag, surge on breakout
    5. Flag range validation: Must be < 50% of pole height
    6. Time filter: Avoid pre-9:45 AM trades
    
    Entry: Above flag high on breakout
    Stop: Below flag low
    Target: 2:1 RR minimum (or measured move = pole height added to breakout)
    """
    name = "bull_flag"
    setup = "Bull Flag"

    # Flag consolidation requirements
    MAX_FLAG_TO_POLE_RATIO = 0.50  # Flag range must be < 50% of pole
    MIN_POLE_MOVE_PCT = 2.0  # Minimum pole move as percentage
    
    # Volume requirements
    POLE_VOLUME_MULTIPLIER = 1.2  # Pole volume should be 1.2x average
    FLAG_VOLUME_DECREASE = 0.8  # Flag volume should be < 80% of pole volume
    BREAKOUT_VOLUME_SURGE = 1.3  # Breakout volume should be 1.3x flag average
    
    # Flag duration limits
    MIN_FLAG_BARS = 3  # Minimum consolidation bars
    MAX_FLAG_BARS = 30  # Maximum consolidation bars
    
    # Peak detection sensitivity
    EXTREMA_ORDER = 3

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
            
            # Detect bull flag pattern dynamically
            pattern = self._detect_bull_flag(bars)
            if pattern is None:
                continue
            
            pole_start_idx, pole_end_idx, flag_start_idx, flag_end_idx, flag_high, flag_low = pattern
            
            # Check for breakout
            signal = self._check_breakout(
                symbol, bars, pattern
            )
            if signal:
                signals.append(signal)
        
        return signals

    def _detect_bull_flag(
        self, bars: pd.DataFrame
    ) -> Optional[Tuple[int, int, int, int, float, float]]:
        """
        Dynamically detect bull flag pattern.
        
        Returns: (pole_start_idx, pole_end_idx, flag_start_idx, flag_end_idx, flag_high, flag_low)
        """
        if len(bars) < 15:
            return None
        
        highs = bars["high"].values
        lows = bars["low"].values
        closes = bars["close"].values
        volumes = bars["volume"].values
        
        avg_volume = float(np.mean(volumes))
        
        # Find local maxima (potential pole tops)
        local_maxima = argrelextrema(highs, np.greater_equal, order=self.EXTREMA_ORDER)[0]
        
        # Find local minima (potential pole bottoms)
        local_minima = argrelextrema(lows, np.less_equal, order=self.EXTREMA_ORDER)[0]
        
        if len(local_maxima) < 1 or len(local_minima) < 1:
            return None
        
        best_pattern = None
        best_score = 0
        
        # Look for pole + flag patterns
        # Work backwards from recent bars
        for pole_top_idx in reversed(local_maxima):
            if pole_top_idx < 5 or pole_top_idx >= len(bars) - self.MIN_FLAG_BARS:
                continue
            
            pole_top = float(highs[pole_top_idx])
            
            # Find pole bottom: look for significant low before pole top
            valid_bottoms = local_minima[local_minima < pole_top_idx]
            if len(valid_bottoms) == 0:
                continue
            
            # Find the lowest point in a reasonable lookback
            lookback_start = max(0, pole_top_idx - 20)
            pole_bottom_candidates = valid_bottoms[valid_bottoms >= lookback_start]
            
            if len(pole_bottom_candidates) == 0:
                # Use the most recent minimum before pole top
                pole_bottom_idx = int(valid_bottoms[-1])
            else:
                # Find the lowest low among candidates
                pole_bottom_idx = int(pole_bottom_candidates[
                    np.argmin(lows[pole_bottom_candidates])
                ])
            
            pole_bottom = float(lows[pole_bottom_idx])
            
            # Validate pole (impulse move)
            pole_height = pole_top - pole_bottom
            pole_move_pct = pole_height / pole_bottom * 100 if pole_bottom > 0 else 0
            
            if pole_move_pct < self.MIN_POLE_MOVE_PCT:
                continue
            
            # Check pole volume (should be above pre-pole average)
            # Use volume BEFORE the pole as baseline (not skewed by pole itself)
            pre_pole_volumes = volumes[:pole_bottom_idx] if pole_bottom_idx > 0 else volumes[:5]
            baseline_volume = float(np.mean(pre_pole_volumes)) if len(pre_pole_volumes) > 0 else avg_volume
            
            pole_bars = range(pole_bottom_idx, pole_top_idx + 1)
            pole_volume = float(np.mean([volumes[i] for i in pole_bars])) if len(list(pole_bars)) > 0 else 0
            
            # Pole volume should be higher than baseline (pre-pole volume)
            if pole_volume < baseline_volume * self.POLE_VOLUME_MULTIPLIER:
                continue
            
            # Now find the flag (consolidation after pole)
            flag_start_idx = pole_top_idx + 1
            
            if flag_start_idx >= len(bars):
                continue
            
            # Analyze consolidation zone after pole
            flag_pattern = self._find_flag_zone(
                bars, flag_start_idx, pole_height, pole_volume
            )
            
            if flag_pattern is None:
                continue
            
            flag_end_idx, flag_high, flag_low = flag_pattern
            
            # Calculate pattern quality score
            flag_range = flag_high - flag_low
            flag_to_pole_ratio = flag_range / pole_height if pole_height > 0 else 1
            
            # Tighter flags score higher
            tightness_score = 1.0 - (flag_to_pole_ratio / self.MAX_FLAG_TO_POLE_RATIO)
            
            # Larger pole moves score higher
            impulse_score = min(1.0, pole_move_pct / 5.0)
            
            pattern_score = (tightness_score * 0.6) + (impulse_score * 0.4)
            
            if pattern_score > best_score:
                best_score = pattern_score
                best_pattern = (
                    pole_bottom_idx, pole_top_idx, 
                    flag_start_idx, flag_end_idx, 
                    flag_high, flag_low
                )
        
        return best_pattern

    def _find_flag_zone(
        self, 
        bars: pd.DataFrame, 
        start_idx: int, 
        pole_height: float,
        pole_volume: float,
    ) -> Optional[Tuple[int, float, float]]:
        """
        Find the flag consolidation zone after the pole.
        
        Returns: (flag_end_idx, flag_high, flag_low) or None
        """
        highs = bars["high"].values
        lows = bars["low"].values
        volumes = bars["volume"].values
        
        max_end = min(start_idx + self.MAX_FLAG_BARS, len(bars))
        
        if start_idx >= len(bars):
            return None
        
        # Initialize flag boundaries
        flag_high = float(highs[start_idx])
        flag_low = float(lows[start_idx])
        flag_end_idx = start_idx
        
        # Scan forward to find the consolidation zone
        for i in range(start_idx, max_end):
            current_high = float(highs[i])
            current_low = float(lows[i])
            
            # Update flag boundaries
            temp_flag_high = max(flag_high, current_high)
            temp_flag_low = min(flag_low, current_low)
            temp_range = temp_flag_high - temp_flag_low
            
            # Flag range must stay < 50% of pole height
            if temp_range > pole_height * self.MAX_FLAG_TO_POLE_RATIO:
                # Flag broken - too wide
                break
            
            # Update flag boundaries
            flag_high = temp_flag_high
            flag_low = temp_flag_low
            flag_end_idx = i
        
        # Validate flag duration
        flag_duration = flag_end_idx - start_idx + 1
        if flag_duration < self.MIN_FLAG_BARS:
            return None
        
        # Check flag volume (should be decreasing compared to pole)
        flag_volumes = volumes[start_idx:flag_end_idx + 1]
        flag_avg_volume = float(np.mean(flag_volumes)) if len(flag_volumes) > 0 else 0
        
        if flag_avg_volume > pole_volume * self.FLAG_VOLUME_DECREASE:
            # Flag volume too high - not a proper consolidation
            return None
        
        return (flag_end_idx, flag_high, flag_low)

    def _check_breakout(
        self, 
        symbol: str, 
        bars: pd.DataFrame, 
        pattern: Tuple,
    ) -> Optional[StrategySignal]:
        """
        Check if price is breaking out of the flag.
        """
        pole_start_idx, pole_end_idx, flag_start_idx, flag_end_idx, flag_high, flag_low = pattern
        
        last = bars.iloc[-1]
        current_close = float(last["close"])
        current_volume = float(last["volume"])
        
        volumes = bars["volume"].values
        
        # Calculate metrics
        pole_height = float(bars.iloc[pole_end_idx]["high"]) - float(bars.iloc[pole_start_idx]["low"])
        flag_range = flag_high - flag_low
        
        # Average volume during flag
        flag_volumes = volumes[flag_start_idx:flag_end_idx + 1]
        flag_avg_volume = float(np.mean(flag_volumes)) if len(flag_volumes) > 0 else 0
        
        # Check for breakout above flag high
        if current_close <= flag_high:
            return None
        
        # Check breakout volume (should surge above flag average)
        # Get volume of last few bars
        recent_volume = float(bars.tail(3)["volume"].mean())
        volume_surge = recent_volume > flag_avg_volume * self.BREAKOUT_VOLUME_SURGE
        
        # Even if no surge, still generate signal but with lower score
        score = 50.0
        
        if volume_surge:
            score += 20
        
        # Tighter flag = higher score
        flag_to_pole_ratio = flag_range / pole_height if pole_height > 0 else 1
        tightness_bonus = (1.0 - flag_to_pole_ratio) * 20
        score += tightness_bonus
        
        # Stronger pole = higher score
        pole_move_pct = pole_height / float(bars.iloc[pole_start_idx]["low"]) * 100
        if pole_move_pct >= 5:
            score += 10
        elif pole_move_pct >= 3:
            score += 5
        
        # Entry and risk management
        entry = float(flag_high + 0.01)
        stop = float(flag_low - 0.01)
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets:
        # T1: 1R
        # T2: 2R or measured move (pole height added to breakout), whichever is greater
        target_t1 = entry + 1.0 * risk
        measured_move = entry + pole_height  # Classic measured move target
        target_t2 = max(entry + 2.0 * risk, measured_move)
        
        # Calculate R:R for measured move
        measured_rr = (measured_move - entry) / risk if risk > 0 else 0
        
        reasons = [
            f"Bull Flag: Pole={pole_height:.2f} pts ({pole_move_pct:.1f}%), Flag range={flag_range:.2f}",
            f"Flag-to-Pole ratio: {flag_to_pole_ratio*100:.1f}% (<50% required ✓)",
        ]
        
        # Flag duration
        flag_duration = flag_end_idx - flag_start_idx + 1
        reasons.append(f"Flag duration: {flag_duration} bars (consolidation)")
        
        if volume_surge:
            reasons.append(f"Breakout volume surge: {recent_volume/flag_avg_volume:.1f}x flag average ✓")
        else:
            reasons.append(f"⚠ Low breakout volume: {recent_volume/flag_avg_volume:.1f}x (waiting for surge)")
        
        reasons.append(f"T1: ₹{target_t1:.2f} (1R) | T2: ₹{target_t2:.2f} (Measured move: {measured_rr:.1f}R)")
        
        return StrategySignal(
            symbol=symbol,
            setup="Bull Flag Breakout",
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


class BearFlagAgent(StrategyAgent):
    """
    Bear Flag Pattern - Inverse of Bull Flag.
    
    Pole: Sharp impulse move DOWN
    Flag: Tight consolidation (slight upward drift is common)
    Breakout: Below flag low on heavy volume
    """
    name = "bear_flag"
    setup = "Bear Flag"

    MAX_FLAG_TO_POLE_RATIO = 0.50
    MIN_POLE_MOVE_PCT = 2.0
    POLE_VOLUME_MULTIPLIER = 1.2
    FLAG_VOLUME_DECREASE = 0.8
    BREAKOUT_VOLUME_SURGE = 1.3
    MIN_FLAG_BARS = 3
    MAX_FLAG_BARS = 30
    EXTREMA_ORDER = 3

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
            
            # Detect bear flag pattern
            pattern = self._detect_bear_flag(bars)
            if pattern is None:
                continue
            
            signal = self._check_breakdown(symbol, bars, pattern)
            if signal:
                signals.append(signal)
        
        return signals

    def _detect_bear_flag(
        self, bars: pd.DataFrame
    ) -> Optional[Tuple[int, int, int, int, float, float]]:
        """Detect bear flag pattern (inverse of bull flag)."""
        if len(bars) < 15:
            return None
        
        highs = bars["high"].values
        lows = bars["low"].values
        volumes = bars["volume"].values
        
        avg_volume = float(np.mean(volumes))
        
        local_maxima = argrelextrema(highs, np.greater_equal, order=self.EXTREMA_ORDER)[0]
        local_minima = argrelextrema(lows, np.less_equal, order=self.EXTREMA_ORDER)[0]
        
        if len(local_maxima) < 1 or len(local_minima) < 1:
            return None
        
        best_pattern = None
        best_score = 0
        
        # Look for pole (down) + flag patterns
        for pole_bottom_idx in reversed(local_minima):
            if pole_bottom_idx < 5 or pole_bottom_idx >= len(bars) - self.MIN_FLAG_BARS:
                continue
            
            pole_bottom = float(lows[pole_bottom_idx])
            
            # Find pole top (high before the drop)
            valid_tops = local_maxima[local_maxima < pole_bottom_idx]
            if len(valid_tops) == 0:
                continue
            
            lookback_start = max(0, pole_bottom_idx - 20)
            pole_top_candidates = valid_tops[valid_tops >= lookback_start]
            
            if len(pole_top_candidates) == 0:
                pole_top_idx = int(valid_tops[-1])
            else:
                pole_top_idx = int(pole_top_candidates[
                    np.argmax(highs[pole_top_candidates])
                ])
            
            pole_top = float(highs[pole_top_idx])
            
            pole_height = pole_top - pole_bottom
            pole_move_pct = pole_height / pole_top * 100 if pole_top > 0 else 0
            
            if pole_move_pct < self.MIN_POLE_MOVE_PCT:
                continue
            
            pole_bars = range(pole_top_idx, pole_bottom_idx + 1)
            pole_volume = float(np.mean([volumes[i] for i in pole_bars])) if len(list(pole_bars)) > 0 else 0
            
            if pole_volume < avg_volume * self.POLE_VOLUME_MULTIPLIER:
                continue
            
            flag_start_idx = pole_bottom_idx + 1
            if flag_start_idx >= len(bars):
                continue
            
            flag_pattern = self._find_flag_zone(bars, flag_start_idx, pole_height, pole_volume)
            if flag_pattern is None:
                continue
            
            flag_end_idx, flag_high, flag_low = flag_pattern
            flag_range = flag_high - flag_low
            flag_to_pole_ratio = flag_range / pole_height if pole_height > 0 else 1
            
            tightness_score = 1.0 - (flag_to_pole_ratio / self.MAX_FLAG_TO_POLE_RATIO)
            impulse_score = min(1.0, pole_move_pct / 5.0)
            pattern_score = (tightness_score * 0.6) + (impulse_score * 0.4)
            
            if pattern_score > best_score:
                best_score = pattern_score
                best_pattern = (pole_top_idx, pole_bottom_idx, flag_start_idx, flag_end_idx, flag_high, flag_low)
        
        return best_pattern

    def _find_flag_zone(
        self, bars: pd.DataFrame, start_idx: int, pole_height: float, pole_volume: float
    ) -> Optional[Tuple[int, float, float]]:
        """Find flag consolidation zone after bearish pole."""
        highs = bars["high"].values
        lows = bars["low"].values
        volumes = bars["volume"].values
        
        max_end = min(start_idx + self.MAX_FLAG_BARS, len(bars))
        
        if start_idx >= len(bars):
            return None
        
        flag_high = float(highs[start_idx])
        flag_low = float(lows[start_idx])
        flag_end_idx = start_idx
        
        for i in range(start_idx, max_end):
            temp_flag_high = max(flag_high, float(highs[i]))
            temp_flag_low = min(flag_low, float(lows[i]))
            temp_range = temp_flag_high - temp_flag_low
            
            if temp_range > pole_height * self.MAX_FLAG_TO_POLE_RATIO:
                break
            
            flag_high = temp_flag_high
            flag_low = temp_flag_low
            flag_end_idx = i
        
        flag_duration = flag_end_idx - start_idx + 1
        if flag_duration < self.MIN_FLAG_BARS:
            return None
        
        flag_volumes = volumes[start_idx:flag_end_idx + 1]
        flag_avg_volume = float(np.mean(flag_volumes)) if len(flag_volumes) > 0 else 0
        
        if flag_avg_volume > pole_volume * self.FLAG_VOLUME_DECREASE:
            return None
        
        return (flag_end_idx, flag_high, flag_low)

    def _check_breakdown(
        self, symbol: str, bars: pd.DataFrame, pattern: Tuple
    ) -> Optional[StrategySignal]:
        """Check for breakdown below flag low."""
        pole_top_idx, pole_bottom_idx, flag_start_idx, flag_end_idx, flag_high, flag_low = pattern
        
        last = bars.iloc[-1]
        current_close = float(last["close"])
        
        volumes = bars["volume"].values
        
        pole_height = float(bars.iloc[pole_top_idx]["high"]) - float(bars.iloc[pole_bottom_idx]["low"])
        flag_range = flag_high - flag_low
        
        flag_volumes = volumes[flag_start_idx:flag_end_idx + 1]
        flag_avg_volume = float(np.mean(flag_volumes)) if len(flag_volumes) > 0 else 0
        
        if current_close >= flag_low:
            return None
        
        recent_volume = float(bars.tail(3)["volume"].mean())
        volume_surge = recent_volume > flag_avg_volume * self.BREAKOUT_VOLUME_SURGE
        
        score = 50.0
        if volume_surge:
            score += 20
        
        flag_to_pole_ratio = flag_range / pole_height if pole_height > 0 else 1
        score += (1.0 - flag_to_pole_ratio) * 20
        
        entry = float(flag_low - 0.01)
        stop = float(flag_high + 0.01)
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        target_t1 = entry - 1.0 * risk
        measured_move = entry - pole_height
        target_t2 = min(entry - 2.0 * risk, measured_move)
        measured_rr = abs(entry - measured_move) / risk if risk > 0 else 0
        
        pole_move_pct = pole_height / float(bars.iloc[pole_top_idx]["high"]) * 100
        
        reasons = [
            f"Bear Flag: Pole drop={pole_height:.2f} pts ({pole_move_pct:.1f}%)",
            f"Flag-to-Pole ratio: {flag_to_pole_ratio*100:.1f}%",
        ]
        
        if volume_surge:
            reasons.append(f"Breakdown volume surge: {recent_volume/flag_avg_volume:.1f}x ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f}")
        
        return StrategySignal(
            symbol=symbol,
            setup="Bear Flag Breakdown",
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
