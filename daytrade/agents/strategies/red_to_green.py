from __future__ import annotations

"""
Red-to-Green / Green-to-Red Strategy - Andrew Aziz's "How to Day Trade for a Living"

From Chapter 7:
"Red to Green is one of my favorite plays for stocks gapping up. The stock opens red
(below yesterday's close), trades down in pre-market or early morning, and then
transitions to green (above yesterday's close). This transition traps shorts who
were betting on downside continuation."

Key Elements per Book:
1. Stock gaps (up or down) significantly
2. Opens in the opposite color (red for gap up, green for gap down)
3. Strong volume on the color transition
4. The transition level (previous close) becomes key support/resistance
5. TIMING: Best trades happen within first 30-60 minutes

Red-to-Green (Long):
- Stock gaps up but opens RED (below previous close)
- Sellers initially push it down
- Buyers step in, price crosses previous close to GREEN
- Shorts scramble to cover - momentum

Green-to-Red (Short):
- Stock gaps down but opens GREEN (above previous close)  
- Buyers initially defend
- Sellers overwhelm, price drops below previous close to RED
- Longs bail out - momentum

Entry: On break above/below previous close with volume
Stop: Below the day's low (long) / Above day's high (short)
Target: PDH for longs, PDL for shorts, or 2R
"""

from datetime import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from daytrade.indicators import vwap
from daytrade.models import StrategySignal
from .base import StrategyAgent


class RedToGreenAgent(StrategyAgent):
    """
    Red-to-Green / Green-to-Red Strategy - Faithful to Andrew Aziz's book.
    
    Detects momentum shifts when:
    - Gapped up stocks transition from RED to GREEN (short covering)
    - Gapped down stocks transition from GREEN to RED (long capitulation)
    
    Key improvements:
    1. Proper gap detection and classification
    2. Clear transition identification with volume confirmation
    3. Time filter for optimal setup window
    4. PDH/PDL as natural targets
    5. HOD/LOD for proper stop placement
    """
    name = "red_to_green"
    setup = "Red-to-Green"

    # Volume requirements
    VOLUME_SPIKE_MULTIPLIER = 1.3
    
    # Minimum gap for valid setup
    MIN_GAP_PCT = 0.5  # At least 0.5% gap
    
    # Best time window for this strategy
    OPTIMAL_START = time(9, 30, 0)  # IST market open
    OPTIMAL_END = time(11, 0, 0)  # First 1.5 hours

    def __init__(
        self,
        avoid_late_entries: bool = True,
    ) -> None:
        self.avoid_late_entries = avoid_late_entries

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
            
            # Time filter
            last = bars.iloc[-1]
            current_time = last.get("date")
            
            if self.avoid_late_entries and current_time is not None:
                if hasattr(current_time, 'time'):
                    bar_time = current_time.time()
                    if bar_time > self.OPTIMAL_END:
                        continue  # Too late for R2G plays
            
            # Get previous close from stocks_in_play data
            sip_row = stocks_in_play[stocks_in_play["symbol"] == symbol]
            if sip_row.empty:
                continue
            
            row = sip_row.iloc[0]
            last_price = float(row.get("last_price", 0))
            gap_pct = float(row.get("gap_pct", 0))
            
            if abs(gap_pct) < self.MIN_GAP_PCT or last_price == 0:
                continue  # Need meaningful gap
            
            # Calculate previous close
            prev_close = last_price / (1 + gap_pct / 100)
            
            # Calculate VWAP
            bars["vwap"] = vwap(bars)
            
            # Check for Red-to-Green (Long)
            r2g_signal = self._check_red_to_green(symbol, bars, prev_close, gap_pct)
            if r2g_signal:
                signals.append(r2g_signal)
            
            # Check for Green-to-Red (Short)
            g2r_signal = self._check_green_to_red(symbol, bars, prev_close, gap_pct)
            if g2r_signal:
                signals.append(g2r_signal)
        
        return signals

    def _check_red_to_green(
        self,
        symbol: str,
        bars: pd.DataFrame,
        prev_close: float,
        gap_pct: float,
    ) -> Optional[StrategySignal]:
        """
        Red-to-Green Long: Stock that gapped up opens RED, transitions to GREEN.
        
        Per book: "Shorts who faded the gap are now trapped and have to cover,
        adding fuel to the upside move."
        """
        first_bar = bars.iloc[0]
        last = bars.iloc[-1]
        prev = bars.iloc[-2] if len(bars) > 1 else last
        
        open_price = float(first_bar["open"])
        current_close = float(last["close"])
        prev_bar_close = float(prev["close"])
        
        # Get day's high and low for targets/stops
        hod = float(bars["high"].max())
        lod = float(bars["low"].min())
        
        # Volume analysis
        avg_volume = float(bars["volume"].mean())
        recent_volume = float(bars.tail(3)["volume"].mean())
        volume_spike = recent_volume > avg_volume * self.VOLUME_SPIKE_MULTIPLIER
        
        # VWAP
        vwap_value = float(last["vwap"])
        
        # Condition 1: Stock gapped UP (gap_pct > 0)
        if gap_pct <= 0:
            return None
        
        # Condition 2: Opened RED (below previous close)
        if open_price >= prev_close:
            return None  # Opened green, not the setup
        
        # Condition 3: Now trading GREEN (above previous close)
        # And this is a FRESH transition (prev bar was below)
        fresh_transition = prev_bar_close < prev_close and current_close > prev_close
        already_green = prev_bar_close >= prev_close  # Already transitioned earlier
        
        if not (fresh_transition or (already_green and current_close > prev_close)):
            # Either not green yet, or transitioned but we can still trade
            if current_close <= prev_close:
                return None
        
        # Volume confirmation is important
        if not volume_spike:
            # Still allow but with lower score
            pass
        
        # Entry and risk
        entry = float(current_close + 0.01)
        stop = float(lod - 0.02)  # Below day's low
        risk = entry - stop
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry + 1.0 * risk
        # T2: Either 2R or HOD (if HOD is higher)
        target_t2 = max(entry + 2.0 * risk, hod)
        
        # Score calculation
        score = 70.0
        
        if fresh_transition:
            score += 10  # Fresh transition is ideal
        
        if volume_spike:
            score += 10
        
        if current_close > vwap_value:
            score += 5  # Above VWAP adds conviction
        
        # Gap strength bonus
        if gap_pct > 3:
            score += 5
        
        reasons = [
            f"Red-to-Green Long: Gapped {gap_pct:.1f}% UP, opened RED, now GREEN",
            f"Previous Close: ₹{prev_close:.2f} (key level)",
            f"Open: ₹{open_price:.2f} (RED) → Current: ₹{current_close:.2f} (GREEN)",
        ]
        
        if fresh_transition:
            reasons.append("Fresh transition - shorts trapped! ✓")
        
        if volume_spike:
            reasons.append(f"Volume surge: {recent_volume/avg_volume:.1f}x ✓")
        else:
            reasons.append(f"⚠ Volume: {recent_volume/avg_volume:.1f}x (watching)")
        
        if current_close > vwap_value:
            reasons.append(f"Above VWAP (₹{vwap_value:.2f}) ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f} (HOD: ₹{hod:.2f})")
        
        return StrategySignal(
            symbol=symbol,
            setup="Red-to-Green Long",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=max(2.0, (target_t2 - entry) / risk),
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )

    def _check_green_to_red(
        self,
        symbol: str,
        bars: pd.DataFrame,
        prev_close: float,
        gap_pct: float,
    ) -> Optional[StrategySignal]:
        """
        Green-to-Red Short: Stock that gapped down opens GREEN, transitions to RED.
        
        Per book: "Longs who tried to buy the dip are now trapped and have to sell,
        adding fuel to the downside move."
        """
        first_bar = bars.iloc[0]
        last = bars.iloc[-1]
        prev = bars.iloc[-2] if len(bars) > 1 else last
        
        open_price = float(first_bar["open"])
        current_close = float(last["close"])
        prev_bar_close = float(prev["close"])
        
        hod = float(bars["high"].max())
        lod = float(bars["low"].min())
        
        avg_volume = float(bars["volume"].mean())
        recent_volume = float(bars.tail(3)["volume"].mean())
        volume_spike = recent_volume > avg_volume * self.VOLUME_SPIKE_MULTIPLIER
        
        vwap_value = float(last["vwap"])
        
        # Condition 1: Stock gapped DOWN (gap_pct < 0)
        if gap_pct >= 0:
            return None
        
        # Condition 2: Opened GREEN (above previous close)
        if open_price <= prev_close:
            return None
        
        # Condition 3: Now trading RED (below previous close)
        fresh_transition = prev_bar_close > prev_close and current_close < prev_close
        already_red = prev_bar_close <= prev_close
        
        if not (fresh_transition or (already_red and current_close < prev_close)):
            if current_close >= prev_close:
                return None
        
        # Entry and risk
        entry = float(current_close - 0.01)
        stop = float(hod + 0.02)  # Above day's high
        risk = stop - entry
        
        if risk <= 0:
            return None
        
        # Targets
        target_t1 = entry - 1.0 * risk
        target_t2 = min(entry - 2.0 * risk, lod)
        
        # Score calculation
        score = 70.0
        
        if fresh_transition:
            score += 10
        
        if volume_spike:
            score += 10
        
        if current_close < vwap_value:
            score += 5
        
        if abs(gap_pct) > 3:
            score += 5
        
        reasons = [
            f"Green-to-Red Short: Gapped {abs(gap_pct):.1f}% DOWN, opened GREEN, now RED",
            f"Previous Close: ₹{prev_close:.2f} (key level)",
            f"Open: ₹{open_price:.2f} (GREEN) → Current: ₹{current_close:.2f} (RED)",
        ]
        
        if fresh_transition:
            reasons.append("Fresh transition - longs trapped! ✓")
        
        if volume_spike:
            reasons.append(f"Volume surge: {recent_volume/avg_volume:.1f}x ✓")
        else:
            reasons.append(f"⚠ Volume: {recent_volume/avg_volume:.1f}x (watching)")
        
        if current_close < vwap_value:
            reasons.append(f"Below VWAP (₹{vwap_value:.2f}) ✓")
        
        reasons.append(f"T1: ₹{target_t1:.2f} | T2: ₹{target_t2:.2f} (LOD: ₹{lod:.2f})")
        
        return StrategySignal(
            symbol=symbol,
            setup="Green-to-Red Short",
            score=min(100.0, float(score)),
            entry=entry,
            stop=stop,
            target=target_t2,
            target_t1=target_t1,
            target_t2=target_t2,
            rr=max(2.0, abs(entry - target_t2) / risk),
            shares=0,
            risk_per_share=risk,
            risk_dollars=0.0,
            status="candidate",
            reasons=reasons,
        )
