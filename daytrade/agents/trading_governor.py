from __future__ import annotations

"""
Trading Governor Agent - Psychological Guardrails per Andrew Aziz

Implements key psychological discipline rules:
1. FOMO/Extension Filter - Don't chase stocks extended from 9 EMA
2. Overtrading Protection - Max trades per day
3. Ticker Lockout - Lock ticker after consecutive losses
4. No Averaging Down - Block adding to losing positions

Per Aziz: "Overtrading is a primary cause of failure"
Per Aziz: "Don't chase extended stocks"
"""

import logging
from datetime import date
from typing import Dict, List, Set, Optional

import pandas as pd
import numpy as np

from daytrade.config import Config
from daytrade.models import StrategySignal
from daytrade.indicators import ema
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


class TradingGovernor:
    """
    Singleton to track trading state and enforce psychological discipline.
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._reset()
        return cls._instance
    
    def _reset(self):
        self.current_date: date = date.today()
        self.trades_today: int = 0
        self.ticker_losses: Dict[str, int] = {}  # symbol -> consecutive losses
        self.locked_tickers: Set[str] = set()
        self.open_positions: Dict[str, float] = {}  # symbol -> entry price (for avg down check)
    
    def _check_new_day(self):
        """Reset counters if new day."""
        if date.today() != self.current_date:
            self.trades_today = 0
            self.ticker_losses = {}
            self.locked_tickers = set()
            self.open_positions = {}
            self.current_date = date.today()
    
    def can_trade(self, max_trades_per_day: int) -> tuple[bool, str]:
        """Check if more trades are allowed today."""
        self._check_new_day()
        
        if self.trades_today >= max_trades_per_day:
            reason = f"MAX TRADES REACHED: {self.trades_today}/{max_trades_per_day} trades today"
            return False, reason
        return True, ""
    
    def is_ticker_locked(self, symbol: str) -> tuple[bool, str]:
        """Check if a specific ticker is locked."""
        self._check_new_day()
        
        if symbol in self.locked_tickers:
            reason = f"TICKER LOCKED: {symbol} - consecutive losses today"
            return True, reason
        return False, ""
    
    def record_trade(self, symbol: str, is_win: bool, lockout_threshold: int = 2) -> None:
        """Record a trade result and potentially lock ticker."""
        self._check_new_day()
        self.trades_today += 1
        
        if is_win:
            # Reset consecutive losses on win
            self.ticker_losses[symbol] = 0
        else:
            # Increment consecutive losses
            self.ticker_losses[symbol] = self.ticker_losses.get(symbol, 0) + 1
            
            # Lock ticker after consecutive losses
            if self.ticker_losses[symbol] >= lockout_threshold:
                self.locked_tickers.add(symbol)
                logger.warning(f"TICKER LOCKOUT: {symbol} locked after {lockout_threshold} consecutive losses")
    
    def record_position_open(self, symbol: str, entry_price: float) -> None:
        """Record when a position is opened (for averaging down check)."""
        self.open_positions[symbol] = entry_price
    
    def record_position_close(self, symbol: str) -> None:
        """Record when a position is closed."""
        if symbol in self.open_positions:
            del self.open_positions[symbol]
    
    def would_average_down(self, symbol: str, current_price: float, side: str) -> bool:
        """
        Check if a trade would constitute averaging down.
        
        Returns True if:
        - We have an open long position AND current_price < entry_price
        - We have an open short position AND current_price > entry_price
        """
        if symbol not in self.open_positions:
            return False
        
        entry_price = self.open_positions[symbol]
        
        if side == "long" and current_price < entry_price:
            return True
        if side == "short" and current_price > entry_price:
            return True
        
        return False
    
    def get_status(self) -> Dict:
        """Get current governor status."""
        return {
            "trades_today": self.trades_today,
            "locked_tickers": list(self.locked_tickers),
            "ticker_losses": dict(self.ticker_losses),
            "open_positions": len(self.open_positions),
            "date": str(self.current_date),
        }


class TradingGovernorAgent(BaseAgent):
    """
    Trading Governor Agent - Filters signals based on psychological discipline.
    
    Runs AFTER strategy detection but BEFORE risk agent.
    """
    name = "trading_governor"
    
    # FOMO/Extension thresholds
    MAX_EXTENSION_PCT = 0.03  # 3% extension from 9 EMA = too extended
    
    def __init__(self):
        self.governor = TradingGovernor()
    
    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        
        if progress is not None:
            progress.set_stage("trading_governor", status="Applying psychological guardrails")
        
        # Check if trading is halted by drawdown guard
        if ctx.get("trading_halted", False):
            return ctx
        
        signals_by_strategy: Dict[str, List[StrategySignal]] = ctx.get("signals", {})
        intraday_data: Dict[str, pd.DataFrame] = ctx.get("intraday_data", {})
        
        if not signals_by_strategy:
            return ctx
        
        # Config
        max_trades = int(config.get("governor.max_trades_per_day", 5))
        enable_fomo_filter = bool(config.get("governor.fomo_filter", True))
        extension_threshold = float(config.get("governor.extension_threshold", self.MAX_EXTENSION_PCT))
        
        # Check max trades limit
        can_trade, trade_reason = self.governor.can_trade(max_trades)
        if not can_trade:
            logger.warning(trade_reason)
            ctx.put("signals", {})
            ctx.put("governor_blocked", trade_reason)
            return ctx
        
        filtered_signals: Dict[str, List[StrategySignal]] = {}
        blocked_count = 0
        
        for strategy, signals in signals_by_strategy.items():
            accepted: List[StrategySignal] = []
            
            for signal in signals:
                symbol = signal.symbol
                
                # 1. Check ticker lockout
                locked, lock_reason = self.governor.is_ticker_locked(symbol)
                if locked:
                    signal.status = "rejected"
                    signal.invalidations.append(lock_reason)
                    blocked_count += 1
                    continue
                
                # 2. FOMO/Extension filter
                if enable_fomo_filter:
                    bars = intraday_data.get(symbol, pd.DataFrame())
                    if not bars.empty:
                        is_extended, ext_reason = self._check_extension(
                            bars, signal.entry, extension_threshold
                        )
                        if is_extended:
                            signal.status = "rejected"
                            signal.invalidations.append(ext_reason)
                            blocked_count += 1
                            continue
                
                accepted.append(signal)
            
            filtered_signals[strategy] = accepted
        
        ctx.put("signals", filtered_signals)
        ctx.put("governor_status", self.governor.get_status())
        
        if blocked_count > 0:
            logger.info(f"Trading Governor: Blocked {blocked_count} signals (FOMO/Lockout)")
        
        return ctx
    
    def _check_extension(
        self, 
        bars: pd.DataFrame, 
        entry_price: float,
        threshold: float
    ) -> tuple[bool, str]:
        """
        Check if price is too extended from 9 EMA.
        
        Per Aziz: "Don't chase extended stocks"
        """
        if len(bars) < 10:
            return False, ""
        
        # Calculate 9 EMA
        close = bars["close"].astype(float)
        ema9 = ema(close, span=9)
        current_ema = float(ema9.iloc[-1])
        
        if current_ema <= 0:
            return False, ""
        
        # Calculate extension percentage
        extension = (entry_price - current_ema) / current_ema
        
        # For longs, check if too far above 9 EMA
        if extension > threshold:
            reason = f"FOMO FILTER: Price extended {extension*100:.1f}% above 9 EMA (max: {threshold*100:.0f}%)"
            return True, reason
        
        # For shorts, check if too far below 9 EMA (negative extension)
        if extension < -threshold:
            reason = f"FOMO FILTER: Price extended {abs(extension)*100:.1f}% below 9 EMA (max: {threshold*100:.0f}%)"
            return True, reason
        
        return False, ""


# Convenience functions
def can_trade_more(config: Config) -> tuple[bool, str]:
    """Quick check if more trades are allowed today."""
    gov = TradingGovernor()
    max_trades = int(config.get("governor.max_trades_per_day", 5))
    return gov.can_trade(max_trades)


def is_ticker_available(symbol: str) -> tuple[bool, str]:
    """Check if a specific ticker is available for trading."""
    gov = TradingGovernor()
    return not gov.is_ticker_locked(symbol)[0], ""
