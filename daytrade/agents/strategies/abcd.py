from __future__ import annotations

from datetime import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from daytrade.models import StrategySignal
from .base import StrategyAgent


class ABCDAgent(StrategyAgent):
    """
    ABCD Pattern Strategy - Faithful to Andrew Aziz's "How to Day Trade for a Living"
    
    The ABCD pattern is a reversal/continuation pattern:
    - A: Swing low (pattern start)
    - B: Swing high (impulse peak)
    - C: Higher low (Fibonacci retracement of A-B, ideally 38.2%-61.8%)
    - D: Breakout continuation (price exceeds B)
    
    Key improvements over rigid implementation:
    1. Dynamic peak/trough detection using scipy.argrelextrema
    2. Fibonacci retracement validation (38.2% - 61.8%)
    3. Multiple entry options: Near C support OR breakout above B
    4. Volume confirmation on AB leg (impulse) and CD leg (continuation)
    5. Time filter: Avoid pre-9:45 AM trades per book recommendation
    
    Entry Options:
    - Aggressive: Enter near C support during retrace stabilization
    - Conservative: Enter on breakout above B
    """
    name = "abcd"
    setup = "ABCD"

    # Fibonacci retracement levels (book implies ~50%, we use 38.2%-61.8% range)
    FIB_MIN = 0.382
    FIB_MAX = 0.618
    FIB_IDEAL = 0.50  # Ideal retracement
    
    # Minimum impulse move (A to B) as percentage of A price
    MIN_IMPULSE_PCT = 1.5  # At least 1.5% move
    
    # Volume surge threshold
    VOLUME_SURGE_MULTIPLIER = 1.2  # AB leg volume should be 1.2x average
    
    # Peak/trough detection order (smaller = more sensitive)
    EXTREMA_ORDER = 3

    def __init__(
        self, 
        entry_mode: str = "breakout",  # "breakout" or "support" or "both"
        avoid_premarket: bool = True,
        session_start: str = "09:45:00",  # Avoid first 30 mins per book
    ) -> None:
        self.entry_mode = entry_mode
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
            
            # Find ABCD patterns using dynamic peak/trough detection
            pattern = self._detect_abcd_pattern(bars)
            if pattern is None:
                continue
            
            a_price, a_idx, b_price, b_idx, c_price, c_idx = pattern
            
            # Get current bar
            last = bars.iloc[-1]
            current_close = float(last["close"])
            current_time = last.get("date")
            
            # Time filter: Skip if before session start (9:45 AM)
            if self.avoid_premarket and current_time is not None:
                if hasattr(current_time, 'time'):
                    bar_time = current_time.time()
                    if bar_time < self.session_start:
                        continue
            
            # Calculate pattern metrics
            ab_move = b_price - a_price
            retrace_ratio = (c_price - a_price) / ab_move if ab_move > 0 else 0
            
            # Validate Fibonacci retracement
            fib_valid = self.FIB_MIN <= retrace_ratio <= self.FIB_MAX
            
            # Volume analysis
            ab_bars = bars.iloc[a_idx:b_idx+1] if b_idx > a_idx else bars.iloc[a_idx:b_idx+1]
            bc_bars = bars.iloc[b_idx:c_idx+1] if c_idx > b_idx else bars.iloc[b_idx:c_idx+1]
            avg_volume = float(bars["volume"].mean())
            
            ab_volume = float(ab_bars["volume"].mean()) if len(ab_bars) > 0 else 0
            volume_surge = ab_volume > avg_volume * self.VOLUME_SURGE_MULTIPLIER
            
            # Calculate score based on pattern quality
            score = self._calculate_pattern_score(
                retrace_ratio=retrace_ratio,
                ab_move_pct=ab_move / a_price * 100,
                fib_valid=fib_valid,
                volume_surge=volume_surge,
            )
            
            # Generate signals based on entry mode
            if self.entry_mode in ("breakout", "both"):
                breakout_signal = self._check_breakout_entry(
                    symbol, bars, pattern, score, fib_valid, volume_surge
                )
                if breakout_signal:
                    signals.append(breakout_signal)
            
            if self.entry_mode in ("support", "both"):
                support_signal = self._check_support_entry(
                    symbol, bars, pattern, score, fib_valid, volume_surge
                )
                if support_signal:
                    signals.append(support_signal)
        
        return signals

    def _detect_abcd_pattern(self, bars: pd.DataFrame) -> Optional[Tuple[float, int, float, int, float, int]]:
        """
        Detect ABCD pattern using dynamic peak/trough detection.
        Uses scipy.argrelextrema for swing high/low identification.
        
        Returns: (A_price, A_idx, B_price, B_idx, C_price, C_idx) or None
        """
        if len(bars) < 15:
            return None
        
        highs = bars["high"].values
        lows = bars["low"].values
        closes = bars["close"].values
        
        # Find local minima (potential A and C points)
        local_minima = argrelextrema(lows, np.less_equal, order=self.EXTREMA_ORDER)[0]
        
        # Find local maxima (potential B points)
        local_maxima = argrelextrema(highs, np.greater_equal, order=self.EXTREMA_ORDER)[0]
        
        if len(local_minima) < 2 or len(local_maxima) < 1:
            return None
        
        # Look for valid ABCD sequence: A (low) -> B (high) -> C (higher low)
        # Work backwards from recent bars to find the most recent pattern
        
        best_pattern = None
        best_score = 0
        
        # Iterate through potential C points (recent lows)
        for c_idx in reversed(local_minima):
            if c_idx < 5:  # Need at least 5 bars before C
                continue
            
            c_price = float(lows[c_idx])
            
            # Find B: highest point before C
            valid_b_indices = local_maxima[local_maxima < c_idx]
            if len(valid_b_indices) == 0:
                continue
            
            b_idx = int(valid_b_indices[-1])  # Most recent high before C
            b_price = float(highs[b_idx])
            
            # Find A: lowest point before B
            valid_a_indices = local_minima[(local_minima < b_idx)]
            if len(valid_a_indices) == 0:
                continue
            
            a_idx = int(valid_a_indices[-1])  # Most recent low before B
            a_price = float(lows[a_idx])
            
            # Validate pattern structure
            if not self._validate_pattern_structure(a_price, b_price, c_price):
                continue
            
            # Calculate pattern quality score
            ab_move = b_price - a_price
            retrace_ratio = (c_price - a_price) / ab_move if ab_move > 0 else 0
            
            # Score based on how close to ideal Fibonacci retrace
            fib_score = 1.0 - abs(retrace_ratio - self.FIB_IDEAL) * 2
            
            if fib_score > best_score:
                best_score = fib_score
                best_pattern = (a_price, a_idx, b_price, b_idx, c_price, c_idx)
        
        return best_pattern

    def _validate_pattern_structure(self, a: float, b: float, c: float) -> bool:
        """Validate ABCD pattern structure requirements."""
        
        # B must be higher than A (impulse up)
        if b <= a:
            return False
        
        # C must be higher than A (higher low)
        if c <= a:
            return False
        
        # C must be lower than B (proper retrace)
        if c >= b:
            return False
        
        # Impulse move (A to B) must be significant
        impulse_pct = (b - a) / a * 100
        if impulse_pct < self.MIN_IMPULSE_PCT:
            return False
        
        # Check Fibonacci retracement
        ab_move = b - a
        retrace_ratio = (c - a) / ab_move
        
        # Allow some tolerance beyond strict Fib levels
        if retrace_ratio < 0.25 or retrace_ratio > 0.75:
            return False
        
        return True

    def _check_breakout_entry(
        self, 
        symbol: str, 
        bars: pd.DataFrame, 
        pattern: Tuple,
        score: float,
        fib_valid: bool,
        volume_surge: bool,
    ) -> Optional[StrategySignal]:
        """
        Conservative entry: Enter on breakout above B.
        Per book: "entering at D on breakout above the B high"
        """
        a_price, a_idx, b_price, b_idx, c_price, c_idx = pattern
        
        last = bars.iloc[-1]
        current_close = float(last["close"])
        
        # Check for breakout above B
        if current_close <= b_price:
            return None
        
        # Verify breakout has volume
        recent_volume = float(bars.tail(3)["volume"].mean())
        avg_volume = float(bars["volume"].mean())
        breakout_volume = recent_volume > avg_volume * 1.1
        
        # Entry just above B
        entry = b_price + 0.01
        
        # Stop just below C (the higher low)
        stop = c_price - 0.01
        
        risk = entry - stop
        if risk <= 0:
            return None
        
        # Target at 2R (book's minimum)
        target_t1 = entry + 1.0 * risk
        target_t2 = entry + 2.0 * risk
        
        # Bonuses for pattern quality
        if fib_valid:
            score += 5
        if volume_surge:
            score += 5
        if breakout_volume:
            score += 3
        
        reasons = [
            f"ABCD Breakout: A={a_price:.2f} → B={b_price:.2f} → C={c_price:.2f}",
        ]
        
        # Add Fibonacci info
        ab_move = b_price - a_price
        retrace_pct = ((c_price - a_price) / ab_move) * 100
        reasons.append(f"Fibonacci retrace: {retrace_pct:.1f}% ({'✓ Valid' if fib_valid else 'Outside ideal range'})")
        
        if volume_surge:
            reasons.append("Volume surge on AB impulse leg ✓")
        if breakout_volume:
            reasons.append("Breakout volume confirmed ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} (1R) | T2: ₹{target_t2:.2f} (2R)")
        
        return StrategySignal(
            symbol=symbol,
            setup="ABCD Breakout",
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

    def _check_support_entry(
        self, 
        symbol: str, 
        bars: pd.DataFrame, 
        pattern: Tuple,
        score: float,
        fib_valid: bool,
        volume_surge: bool,
    ) -> Optional[StrategySignal]:
        """
        Aggressive entry: Enter near C support during retrace stabilization.
        Per book: "entering near support levels" for lower risk.
        """
        a_price, a_idx, b_price, b_idx, c_price, c_idx = pattern
        
        last = bars.iloc[-1]
        current_close = float(last["close"])
        current_low = float(last["low"])
        
        # Check if price is near C level (within 0.5% tolerance)
        c_tolerance = c_price * 0.005
        near_c_support = abs(current_low - c_price) <= c_tolerance
        
        # Also check if price is bouncing off C (close above low)
        bounce_forming = current_close > current_low and current_low <= c_price * 1.01
        
        if not (near_c_support or bounce_forming):
            return None
        
        # Check for decreasing volume on BC leg (healthy retrace)
        bc_bars = bars.iloc[b_idx:c_idx+1] if c_idx > b_idx else pd.DataFrame()
        ab_bars = bars.iloc[a_idx:b_idx+1] if b_idx > a_idx else pd.DataFrame()
        
        bc_volume = float(bc_bars["volume"].mean()) if len(bc_bars) > 0 else 0
        ab_volume = float(ab_bars["volume"].mean()) if len(ab_bars) > 0 else 0
        healthy_retrace = bc_volume < ab_volume if ab_volume > 0 else True
        
        # Entry at current price (near C support)
        entry = current_close + 0.01
        
        # Stop just below C with buffer
        stop = c_price - (c_price * 0.005)  # 0.5% below C
        
        # Alternative: stop below A if C is too close
        if entry - stop < entry * 0.005:
            stop = a_price - 0.01
        
        risk = entry - stop
        if risk <= 0:
            return None
        
        # Target at B (first target) and 2R (second target)
        target_t1 = b_price  # Natural resistance at prior high
        target_t2 = entry + 2.0 * risk
        
        # Calculate actual R:R to B
        rr_to_b = (b_price - entry) / risk if risk > 0 else 0
        
        # Bonuses for pattern quality
        if fib_valid:
            score += 8  # Higher bonus for support entry with good fib
        if healthy_retrace:
            score += 5
        if volume_surge:
            score += 3
        
        # Support entries get score boost (lower risk)
        score += 5
        
        reasons = [
            f"ABCD Support Entry: A={a_price:.2f} → B={b_price:.2f} → C={c_price:.2f}",
        ]
        
        # Add Fibonacci info
        ab_move = b_price - a_price
        retrace_pct = ((c_price - a_price) / ab_move) * 100
        reasons.append(f"Fibonacci retrace: {retrace_pct:.1f}% ({'✓ Valid' if fib_valid else '⚠ Outside ideal'})")
        
        if healthy_retrace:
            reasons.append("Low volume on BC retrace (healthy pullback) ✓")
        
        reasons.append(f"T1: ₹{b_price:.2f} (Prior High B) | R:R to B = {rr_to_b:.1f}:1")
        reasons.append(f"T2: ₹{target_t2:.2f} (2R extension)")
        
        return StrategySignal(
            symbol=symbol,
            setup="ABCD Support Dip",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=max(2.0, rr_to_b),
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _calculate_pattern_score(
        self,
        retrace_ratio: float,
        ab_move_pct: float,
        fib_valid: bool,
        volume_surge: bool,
    ) -> float:
        """
        Calculate pattern quality score (0-100).
        """
        score = 50.0  # Base score
        
        # Fibonacci quality (up to +20)
        if fib_valid:
            # Bonus for being close to ideal 50% retrace
            fib_quality = 1.0 - abs(retrace_ratio - self.FIB_IDEAL) * 2
            score += fib_quality * 20
        else:
            # Small penalty for being outside fib range
            score -= 5
        
        # Impulse strength (up to +15)
        if ab_move_pct >= 3.0:
            score += 15
        elif ab_move_pct >= 2.0:
            score += 10
        elif ab_move_pct >= self.MIN_IMPULSE_PCT:
            score += 5
        
        # Volume confirmation (up to +10)
        if volume_surge:
            score += 10
        
        return max(0.0, min(100.0, score))
