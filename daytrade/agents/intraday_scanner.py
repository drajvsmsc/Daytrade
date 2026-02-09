from __future__ import annotations

"""
Intraday Scanner Agent - Andrew Aziz's Plan B

Per Chapter 3: When pre-market gappers are scarce, Aziz switches to intraday scanners
to find stocks making significant moves DURING the trading session.

"When there are no quality gappers, I scan for stocks making new highs or lows,
breaking out of ranges, or showing unusual volume during the trading session."

This scanner activates when:
1. Strict gapper filters return fewer than N candidates (trigger_threshold)
2. Current time is within the intraday scanning window (post-ORB)

It looks for:
- Stocks making new intraday highs/lows
- Breakouts from opening range
- Unusual volume surges during the session
- Flag patterns forming after morning moves
"""

import logging
from datetime import time
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

from daytrade.config import Config
from daytrade.indicators import vwap, ema
from daytrade.models import StrategySignal
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


class IntradayScannerAgent(BaseAgent):
    """
    Intraday Scanner - Aziz's fallback when gappers are scarce.
    
    Scans for:
    1. New Intraday High/Low (NIDH/NIDL) - momentum continuation
    2. ORB Contenders - stocks consolidating near ORB levels
    3. Volume Surge - unusual intraday volume spikes
    4. VWAP Recross - stocks reclaiming/losing VWAP with conviction
    """
    name = "intraday_scanner"

    # Default time window for intraday scanning
    DEFAULT_START = time(9, 45, 0)   # Post-ORB
    DEFAULT_END = time(15, 0, 0)     # Before close

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        
        # Check if intraday scanner is enabled
        if not config.get("intraday_scanner.enabled", True):
            return ctx
        
        # Get current stocks in play count
        stocks_in_play = ctx.get("stocks_in_play", pd.DataFrame())
        trigger_threshold = int(config.get("intraday_scanner.trigger_threshold", 2))
        
        # Check if we should activate (when gappers are scarce)
        gapper_count = len(stocks_in_play) if not stocks_in_play.empty else 0
        force_scan = ctx.get("force_intraday_scan", False)
        
        if gapper_count >= trigger_threshold and not force_scan:
            logger.info(f"Intraday Scanner: {gapper_count} gappers found, skipping intraday scan")
            return ctx
        
        logger.info(f"Intraday Scanner: Only {gapper_count} gappers, activating fallback scan")
        
        if progress is not None:
            progress.set_stage("intraday_scan", status="Scanning for intraday setups")
        
        intraday_data: Dict[str, pd.DataFrame] = ctx.get("intraday_data", {})
        symbols = ctx.get("symbols", [])
        
        # Config
        min_rel_volume = float(config.get("intraday_scanner.min_rel_volume", 1.2))
        min_move_pct = float(config.get("intraday_scanner.min_recent_move", 1.0))
        time_filter = config.get("intraday_scanner.time_filter", ["09:45", "15:00"])
        
        # Parse time filter
        try:
            start_time = time(int(time_filter[0].split(":")[0]), int(time_filter[0].split(":")[1]))
            end_time = time(int(time_filter[1].split(":")[0]), int(time_filter[1].split(":")[1]))
        except:
            start_time, end_time = self.DEFAULT_START, self.DEFAULT_END
        
        intraday_candidates: List[Dict] = []
        
        for symbol in symbols:
            bars = intraday_data.get(symbol, pd.DataFrame())
            if len(bars) < 15:
                continue
            
            bars = bars.reset_index(drop=True).copy()
            
            # Time check
            last = bars.iloc[-1]
            current_time = last.get("date")
            if current_time is not None and hasattr(current_time, 'time'):
                bar_time = current_time.time()
                if bar_time < start_time or bar_time > end_time:
                    continue
            
            # Calculate metrics
            result = self._analyze_intraday_setup(bars, min_rel_volume, min_move_pct)
            if result:
                result["symbol"] = symbol
                intraday_candidates.append(result)
        
        # Convert to DataFrame and add to stocks_in_play
        if intraday_candidates:
            intraday_df = pd.DataFrame(intraday_candidates)
            
            # Merge with existing stocks_in_play
            if not stocks_in_play.empty:
                # Mark intraday candidates
                intraday_df["source"] = "intraday"
                stocks_in_play["source"] = "gapper" if "source" not in stocks_in_play.columns else stocks_in_play["source"]
                combined = pd.concat([stocks_in_play, intraday_df], ignore_index=True)
            else:
                intraday_df["source"] = "intraday"
                combined = intraday_df
            
            ctx.put("stocks_in_play", combined)
            logger.info(f"Intraday Scanner: Added {len(intraday_candidates)} intraday candidates")
        
        return ctx

    def _analyze_intraday_setup(
        self, 
        bars: pd.DataFrame, 
        min_rel_volume: float,
        min_move_pct: float
    ) -> Dict:
        """
        Analyze a stock for intraday setups.
        
        Returns candidate info if valid setup found, None otherwise.
        """
        last = bars.iloc[-1]
        
        # Calculate VWAP
        bars["vwap"] = vwap(bars)
        vwap_value = float(bars.iloc[-1]["vwap"])
        
        # Current price metrics
        current_close = float(last["close"])
        current_high = float(last["high"])
        current_low = float(last["low"])
        current_volume = float(last["volume"])
        
        # Session metrics
        session_high = float(bars["high"].max())
        session_low = float(bars["low"].min())
        session_open = float(bars.iloc[0]["open"])
        avg_volume = float(bars["volume"].mean())
        
        # Opening range (first 3 bars ~15 min)
        or_bars = bars.iloc[:3]
        or_high = float(or_bars["high"].max())
        or_low = float(or_bars["low"].min())
        
        # Calculate relative volume
        rel_volume = current_volume / avg_volume if avg_volume > 0 else 0
        
        # Calculate move from open
        move_from_open = (current_close - session_open) / session_open * 100 if session_open > 0 else 0
        
        # Calculate recent momentum (last 5 bars)
        recent_bars = bars.tail(5)
        recent_move = (float(recent_bars.iloc[-1]["close"]) - float(recent_bars.iloc[0]["open"])) / float(recent_bars.iloc[0]["open"]) * 100
        
        # Check for valid intraday setup
        setup_type = None
        score = 50.0
        reasons = []
        
        # 1. New Intraday High (NIDH)
        if current_high >= session_high * 0.998:  # Within 0.2% of session high
            setup_type = "NIDH"
            score += 10
            reasons.append(f"📈 Making New Intraday High: ₹{current_high:.2f}")
            reasons.append(f"Session range: ₹{session_low:.2f} - ₹{session_high:.2f}")
        
        # 2. New Intraday Low (NIDL)
        elif current_low <= session_low * 1.002:  # Within 0.2% of session low
            setup_type = "NIDL"
            score += 10
            reasons.append(f"📉 Making New Intraday Low: ₹{current_low:.2f}")
            reasons.append(f"Session range: ₹{session_low:.2f} - ₹{session_high:.2f}")
        
        # 3. ORB Breakout candidate (hovering near ORB levels)
        elif current_close > or_high and abs(recent_move) < 1.0:
            setup_type = "ORB_LONG"
            score += 5
            reasons.append(f"🔼 Above Opening Range: ₹{or_high:.2f}")
            reasons.append(f"Consolidating above ORB - watch for continuation")
        
        elif current_close < or_low and abs(recent_move) < 1.0:
            setup_type = "ORB_SHORT"
            score += 5
            reasons.append(f"🔽 Below Opening Range: ₹{or_low:.2f}")
            reasons.append(f"Consolidating below ORB - watch for continuation")
        
        # 4. Strong intraday move
        elif abs(move_from_open) >= min_move_pct:
            if move_from_open > 0:
                setup_type = "INTRADAY_BULL"
                reasons.append(f"📈 Strong intraday move: {move_from_open:+.1f}% from open")
            else:
                setup_type = "INTRADAY_BEAR"
                reasons.append(f"📉 Strong intraday move: {move_from_open:+.1f}% from open")
        
        if not setup_type:
            return None
        
        # Volume check
        if rel_volume >= min_rel_volume:
            score += 10
            reasons.append(f"✅ Relative Volume: {rel_volume:.1f}x")
        else:
            reasons.append(f"⚠️ Low RelVol: {rel_volume:.1f}x")
        
        # VWAP position
        if current_close > vwap_value:
            reasons.append(f"Above VWAP (₹{vwap_value:.2f})")
            if setup_type in ["NIDH", "ORB_LONG", "INTRADAY_BULL"]:
                score += 5
        else:
            reasons.append(f"Below VWAP (₹{vwap_value:.2f})")
            if setup_type in ["NIDL", "ORB_SHORT", "INTRADAY_BEAR"]:
                score += 5
        
        return {
            "last_price": current_close,
            "gap_pct": move_from_open,  # Using intraday move as proxy
            "rel_volume": rel_volume,
            "avg_volume": avg_volume,
            "setup_type": setup_type,
            "score": min(100.0, score),
            "reasons": reasons,
            "vwap": vwap_value,
            "or_high": or_high,
            "or_low": or_low,
            "session_high": session_high,
            "session_low": session_low,
        }
