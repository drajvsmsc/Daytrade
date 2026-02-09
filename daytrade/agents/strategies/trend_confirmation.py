from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

from daytrade.indicators import ema, macd


class TrendConfirmation:
    """
    Higher Timeframe Trend Confirmation based on Andrew Aziz's Triple Screen adaptation.
    
    Uses daily data to confirm trend direction before taking intraday trades.
    Helps filter out low-probability setups by ensuring intraday trades align
    with the higher timeframe trend.
    """
    
    @staticmethod
    def get_daily_trend(daily_data: pd.DataFrame) -> Tuple[str, float, List[str]]:
        """
        Analyze daily data to determine the overall trend direction.
        
        Returns:
            Tuple of (trend_direction, trend_strength, reasons)
            - trend_direction: "bullish", "bearish", or "neutral"
            - trend_strength: 0.0 to 1.0 (higher = stronger trend)
            - reasons: list of factors determining the trend
        """
        if daily_data.empty or len(daily_data) < 20:
            return "neutral", 0.0, ["Insufficient daily data"]
        
        daily = daily_data.tail(30).reset_index(drop=True)
        
        reasons = []
        bullish_score = 0
        bearish_score = 0
        
        # 1. EMA Stack (9 > 20 > 50 is bullish, opposite is bearish)
        ema9 = ema(daily["close"], 9)
        ema20 = ema(daily["close"], 20)
        
        if len(ema9) < 5 or len(ema20) < 5:
            return "neutral", 0.0, ["Insufficient EMA data"]
        
        last_ema9 = float(ema9.iloc[-1])
        last_ema20 = float(ema20.iloc[-1])
        last_close = float(daily.iloc[-1]["close"])
        
        if last_close > last_ema9 > last_ema20:
            bullish_score += 2
            reasons.append("Daily: Price > 9 EMA > 20 EMA (Bullish Stack)")
        elif last_close < last_ema9 < last_ema20:
            bearish_score += 2
            reasons.append("Daily: Price < 9 EMA < 20 EMA (Bearish Stack)")
        elif last_close > last_ema20:
            bullish_score += 1
            reasons.append("Daily: Price above 20 EMA")
        else:
            bearish_score += 1
            reasons.append("Daily: Price below 20 EMA")
        
        # 2. Price making higher highs and higher lows (or lower lows)
        recent = daily.tail(10)
        highs = recent["high"].values
        lows = recent["low"].values
        
        higher_highs = sum(1 for i in range(1, len(highs)) if highs[i] > highs[i-1]) >= 4
        higher_lows = sum(1 for i in range(1, len(lows)) if lows[i] > lows[i-1]) >= 4
        lower_highs = sum(1 for i in range(1, len(highs)) if highs[i] < highs[i-1]) >= 4
        lower_lows = sum(1 for i in range(1, len(lows)) if lows[i] < lows[i-1]) >= 4
        
        if higher_highs and higher_lows:
            bullish_score += 2
            reasons.append("Daily: Higher Highs + Higher Lows pattern")
        elif lower_highs and lower_lows:
            bearish_score += 2
            reasons.append("Daily: Lower Highs + Lower Lows pattern")
        
        # 3. MACD analysis
        macd_line, signal_line, histogram = macd(daily["close"])
        if len(macd_line) >= 3 and len(histogram) >= 3:
            last_macd = float(macd_line.iloc[-1])
            last_signal = float(signal_line.iloc[-1])
            last_hist = float(histogram.iloc[-1])
            prev_hist = float(histogram.iloc[-2])
            
            if last_macd > last_signal and last_hist > 0:
                bullish_score += 1
                reasons.append("Daily: MACD above signal, positive histogram")
            elif last_macd < last_signal and last_hist < 0:
                bearish_score += 1
                reasons.append("Daily: MACD below signal, negative histogram")
            
            # Histogram momentum
            if last_hist > prev_hist and last_hist > 0:
                bullish_score += 1
                reasons.append("Daily: MACD histogram expanding bullish")
            elif last_hist < prev_hist and last_hist < 0:
                bearish_score += 1
                reasons.append("Daily: MACD histogram expanding bearish")
        
        # Calculate final trend
        total_score = bullish_score + bearish_score
        if total_score == 0:
            return "neutral", 0.0, ["No clear trend signals"]
        
        if bullish_score > bearish_score:
            strength = min(1.0, bullish_score / 6.0)  # Max score is ~6
            return "bullish", strength, reasons
        elif bearish_score > bullish_score:
            strength = min(1.0, bearish_score / 6.0)
            return "bearish", strength, reasons
        else:
            return "neutral", 0.3, reasons
    
    @staticmethod
    def filter_signal_by_trend(
        signal_type: str,  # "long" or "short"
        trend_direction: str,
        trend_strength: float,
        min_strength: float = 0.3,
    ) -> Tuple[bool, str]:
        """
        Determine if an intraday signal aligns with the daily trend.
        
        Args:
            signal_type: "long" or "short"
            trend_direction: "bullish", "bearish", or "neutral"
            trend_strength: 0.0 to 1.0
            min_strength: Minimum trend strength required
            
        Returns:
            Tuple of (should_take_trade, reason)
        """
        if trend_direction == "neutral":
            return True, "Neutral trend - proceed with caution"
        
        if trend_strength < min_strength:
            return True, f"Weak trend ({trend_strength:.1%}) - trade allowed"
        
        if signal_type == "long" and trend_direction == "bullish":
            return True, f"Long trade aligned with bullish daily trend ({trend_strength:.1%})"
        elif signal_type == "short" and trend_direction == "bearish":
            return True, f"Short trade aligned with bearish daily trend ({trend_strength:.1%})"
        elif signal_type == "long" and trend_direction == "bearish":
            return False, f"Long trade against bearish daily trend ({trend_strength:.1%}) - FILTERED"
        elif signal_type == "short" and trend_direction == "bullish":
            return False, f"Short trade against bullish daily trend ({trend_strength:.1%}) - FILTERED"
        
        return True, "Trade allowed"


def confirm_with_macd(bars: pd.DataFrame, direction: str = "long") -> Tuple[bool, str]:
    """
    Use MACD to confirm intraday trade direction.
    
    Args:
        bars: Intraday OHLCV data
        direction: "long" or "short"
        
    Returns:
        Tuple of (is_confirmed, reason)
    """
    if len(bars) < 26:  # Need enough data for MACD
        return True, "Insufficient data for MACD - proceeding without confirmation"
    
    macd_line, signal_line, histogram = macd(bars["close"])
    
    if len(histogram) < 3:
        return True, "MACD calculation incomplete"
    
    last_hist = float(histogram.iloc[-1])
    prev_hist = float(histogram.iloc[-2])
    last_macd = float(macd_line.iloc[-1])
    last_signal = float(signal_line.iloc[-1])
    
    if direction == "long":
        # For longs, want MACD turning bullish
        if last_macd > last_signal:
            if last_hist > prev_hist:
                return True, "MACD bullish crossover with expanding histogram ✓"
            return True, "MACD above signal line ✓"
        elif last_hist > prev_hist and last_hist > -0.1:  # Histogram improving
            return True, "MACD histogram improving ✓"
        else:
            return False, "MACD bearish - long not confirmed"
    else:  # short
        if last_macd < last_signal:
            if last_hist < prev_hist:
                return True, "MACD bearish crossover with expanding histogram ✓"
            return True, "MACD below signal line ✓"
        elif last_hist < prev_hist and last_hist < 0.1:
            return True, "MACD histogram declining ✓"
        else:
            return False, "MACD bullish - short not confirmed"
