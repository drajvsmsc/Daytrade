from __future__ import annotations

"""
Trend Filter Agent - Andrew Aziz's Triple Screen Methodology

Instead of blocking counter-trend signals, this filter now:
1. Shows ALL signals (nothing gets hidden)
2. Marks counter-trend signals with warnings
3. Reduces score for counter-trend trades
4. Adds trend status to each signal for informed decision making

This allows traders to see all opportunities while understanding the risk level.
"""

import logging
from typing import Dict, List

import pandas as pd

from daytrade.config import Config
from daytrade.models import StrategySignal
from .base import AgentContext, BaseAgent
from .strategies.trend_confirmation import TrendConfirmation, confirm_with_macd

logger = logging.getLogger(__name__)


class TrendFilterAgent(BaseAgent):
    """
    Trend Filter Agent implementing Andrew Aziz's Triple Screen methodology.
    
    This agent:
    1. Analyzes daily timeframe to determine overall trend
    2. Marks signals that go against the trend (but doesn't filter them)
    3. Adjusts score based on trend alignment
    4. Confirms signals with MACD (adds bonus for confirmation)
    5. Adds partial profit targets (T1, T2)
    
    Per Andrew Aziz: "Trade with the trend for higher probability."
    Counter-trend trades are shown but with reduced scores and warnings.
    """
    name = "trend_filter"

    # Score adjustments
    COUNTER_TREND_PENALTY = 15  # Reduce score by 15 for counter-trend
    WITH_TREND_BONUS = 10       # Add 10 points for with-trend trades
    MACD_CONFIRM_BONUS = 5      # Add 5 points for MACD confirmation
    MACD_DIVERGE_PENALTY = 10   # Reduce 10 points if MACD diverges

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        if progress is not None:
            progress.set_stage("trend_filter", status="Applying trend confirmation")

        signals_by_strategy: Dict[str, List[StrategySignal]] = ctx.get("signals", {})
        daily_data: Dict[str, pd.DataFrame] = ctx.get("daily_data", {})
        intraday_data: Dict[str, pd.DataFrame] = ctx.get("intraday_data", {})
        
        if not signals_by_strategy:
            return ctx

        # Configuration
        enable_trend_filter = bool(config.get("trend_filter.enabled", True))
        min_trend_strength = float(config.get("trend_filter.min_strength", 0.5))
        enable_macd_confirmation = bool(config.get("trend_filter.macd_confirmation", True))
        block_counter_trend = bool(config.get("trend_filter.block_counter_trend", False))  # NEW: Option to block
        
        # Cache for daily trend analysis per symbol
        trend_cache: Dict[str, tuple] = {}
        
        processed_signals: Dict[str, List[StrategySignal]] = {}
        
        for strategy, signals in signals_by_strategy.items():
            processed: List[StrategySignal] = []
            
            for signal in signals:
                symbol = signal.symbol
                
                # Get or compute daily trend
                if symbol not in trend_cache:
                    daily = daily_data.get(symbol, pd.DataFrame())
                    if not daily.empty:
                        trend_dir, trend_str, reasons = TrendConfirmation.get_daily_trend(daily)
                        trend_cache[symbol] = (trend_dir, trend_str, reasons)
                    else:
                        trend_cache[symbol] = ("neutral", 0.0, ["No daily data available"])
                
                trend_direction, trend_strength, trend_reasons = trend_cache[symbol]
                
                # Determine if this is a long or short signal
                is_long = signal.target > signal.entry
                signal_type = "long" if is_long else "short"
                
                # Analyze trend alignment
                if enable_trend_filter:
                    alignment = self._analyze_trend_alignment(
                        signal_type=signal_type,
                        trend_direction=trend_direction,
                        trend_strength=trend_strength,
                        min_strength=min_trend_strength,
                    )
                    
                    # Add trend info to signal
                    signal.daily_trend = trend_direction
                    signal.trend_strength = trend_strength
                    
                    # Apply score adjustments based on alignment
                    if alignment == "with_trend":
                        signal.score = min(100.0, signal.score + self.WITH_TREND_BONUS)
                        signal.reasons.insert(0, f"✅ WITH TREND: Daily trend is {trend_direction} ({trend_strength*100:.0f}%)")
                        signal.status = "confirmed"
                    
                    elif alignment == "counter_trend":
                        # Optionally block counter-trend trades
                        if block_counter_trend and trend_strength >= min_trend_strength:
                            signal.status = "filtered"
                            signal.invalidations.append(f"Counter-trend: {signal_type} vs {trend_direction} trend")
                            logger.info(f"Blocked {signal.symbol} {signal.setup}: Counter-trend trade")
                            continue
                        
                        # Otherwise, show with warning and reduced score
                        signal.score = max(0.0, signal.score - self.COUNTER_TREND_PENALTY)
                        signal.reasons.insert(0, f"⚠️ COUNTER-TREND: {signal_type.upper()} trade vs {trend_direction} daily trend ({trend_strength*100:.0f}%)")
                        signal.status = "caution"
                    
                    else:  # neutral
                        signal.reasons.insert(0, f"➖ NEUTRAL: Daily trend unclear ({trend_strength*100:.0f}%)")
                        signal.status = "candidate"
                
                # MACD confirmation (add bonus/penalty, don't block)
                if enable_macd_confirmation:
                    intraday = intraday_data.get(symbol, pd.DataFrame())
                    if not intraday.empty:
                        macd_confirmed, macd_reason = confirm_with_macd(intraday, signal_type)
                        signal.macd_confirmed = macd_confirmed
                        
                        if macd_confirmed:
                            signal.score = min(100.0, signal.score + self.MACD_CONFIRM_BONUS)
                            signal.reasons.append(f"✅ {macd_reason}")
                        else:
                            signal.score = max(0.0, signal.score - self.MACD_DIVERGE_PENALTY)
                            signal.reasons.append(f"⚠️ {macd_reason}")
                
                # Calculate partial profit targets
                risk = abs(signal.entry - signal.stop)
                if is_long:
                    signal.target_t1 = signal.entry + 1.0 * risk  # 1R
                    signal.target_t2 = signal.entry + 2.0 * risk  # 2R
                else:
                    signal.target_t1 = signal.entry - 1.0 * risk
                    signal.target_t2 = signal.entry - 2.0 * risk
                
                # Add scaling out instruction
                signal.reasons.append(f"📊 T1 (1R): ₹{signal.target_t1:.2f} - Sell 50%")
                signal.reasons.append(f"🎯 T2 (2R): ₹{signal.target_t2:.2f} - Close remaining")
                
                processed.append(signal)
            
            processed_signals[strategy] = processed
        
        ctx.put("signals", processed_signals)
        
        # Log summary
        total_original = sum(len(sigs) for sigs in signals_by_strategy.values())
        total_processed = sum(len(sigs) for sigs in processed_signals.values())
        
        # Count by status
        with_trend = sum(1 for sigs in processed_signals.values() for s in sigs if s.status == "confirmed")
        counter_trend = sum(1 for sigs in processed_signals.values() for s in sigs if s.status == "caution")
        neutral = sum(1 for sigs in processed_signals.values() for s in sigs if s.status == "candidate")
        
        logger.info(f"Trend Filter: {total_processed} signals (✅ {with_trend} with-trend, ⚠️ {counter_trend} counter-trend, ➖ {neutral} neutral)")
        
        return ctx
    
    def _analyze_trend_alignment(
        self,
        signal_type: str,
        trend_direction: str,
        trend_strength: float,
        min_strength: float,
    ) -> str:
        """
        Analyze how the signal aligns with the daily trend.
        
        Returns:
            - "with_trend": Signal direction matches strong trend
            - "counter_trend": Signal goes against strong trend
            - "neutral": Trend is weak or unclear
        """
        # If trend is too weak, consider it neutral
        if trend_strength < min_strength:
            return "neutral"
        
        # Bullish trend
        if trend_direction == "bullish":
            if signal_type == "long":
                return "with_trend"
            else:
                return "counter_trend"
        
        # Bearish trend
        elif trend_direction == "bearish":
            if signal_type == "short":
                return "with_trend"
            else:
                return "counter_trend"
        
        return "neutral"
