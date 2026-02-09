from __future__ import annotations

"""
Drawdown Guard Agent - Per Andrew Aziz's 6% Rule

Implements the "Piranha Stop" - circuit breaker that halts all trading when:
1. Daily loss exceeds max_daily_loss (typically 1-2% of account)
2. Monthly loss exceeds 6% of account equity

Per Aziz: "Success in day trading comes from risk management."
This agent prevents "death by a thousand cuts" and revenge trading.
"""

import logging
from datetime import datetime, date
from typing import Dict, Optional

from daytrade.config import Config
from .base import AgentContext, BaseAgent

logger = logging.getLogger(__name__)


class DrawdownGuard:
    """
    Singleton to track cumulative daily/monthly P&L across sessions.
    In production, this would persist to a database.
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._reset()
        return cls._instance
    
    def _reset(self):
        self.daily_pnl: float = 0.0
        self.monthly_pnl: float = 0.0
        self.current_date: date = date.today()
        self.current_month: int = date.today().month
        self.trades_today: int = 0
        self.is_locked: bool = False
        self.lock_reason: str = ""
    
    def record_trade(self, pnl: float) -> None:
        """Record a trade's P&L."""
        today = date.today()
        
        # Reset daily if new day
        if today != self.current_date:
            self.daily_pnl = 0.0
            self.trades_today = 0
            self.current_date = today
            self.is_locked = False
            self.lock_reason = ""
        
        # Reset monthly if new month
        if today.month != self.current_month:
            self.monthly_pnl = 0.0
            self.current_month = today.month
        
        self.daily_pnl += pnl
        self.monthly_pnl += pnl
        self.trades_today += 1
    
    def check_limits(self, max_daily_loss: float, account_size: float) -> tuple[bool, str]:
        """
        Check if trading should be halted.
        
        Returns:
            (should_halt, reason)
        """
        if self.is_locked:
            return True, self.lock_reason
        
        # Daily loss check
        if self.daily_pnl < -max_daily_loss:
            self.is_locked = True
            self.lock_reason = f"DAILY CIRCUIT BREAKER: Lost ₹{abs(self.daily_pnl):,.0f} (max: ₹{max_daily_loss:,.0f})"
            logger.critical(self.lock_reason)
            return True, self.lock_reason
        
        # 6% Monthly rule
        monthly_max_loss = account_size * 0.06
        if self.monthly_pnl < -monthly_max_loss:
            self.is_locked = True
            self.lock_reason = f"MONTHLY 6% RULE: Lost ₹{abs(self.monthly_pnl):,.0f} (6% of ₹{account_size:,.0f})"
            logger.critical(self.lock_reason)
            return True, self.lock_reason
        
        # Warning at 50% of daily limit
        if self.daily_pnl < -(max_daily_loss * 0.5):
            warning = f"⚠️ WARNING: 50% of daily loss limit reached (₹{abs(self.daily_pnl):,.0f})"
            logger.warning(warning)
        
        return False, ""
    
    def get_status(self) -> Dict:
        """Get current drawdown status."""
        return {
            "daily_pnl": self.daily_pnl,
            "monthly_pnl": self.monthly_pnl,
            "trades_today": self.trades_today,
            "is_locked": self.is_locked,
            "lock_reason": self.lock_reason,
            "date": str(self.current_date),
        }


class DrawdownGuardAgent(BaseAgent):
    """
    Drawdown Guard Agent - Pre-trade circuit breaker.
    
    This agent runs BEFORE strategy execution and can halt all trading
    if drawdown limits are exceeded.
    """
    name = "drawdown_guard"
    
    def __init__(self):
        self.guard = DrawdownGuard()
    
    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        
        if progress is not None:
            progress.set_stage("drawdown_guard", status="Checking drawdown limits")
        
        # Get config values
        account_size = float(config.get("risk.account_size", 100000))
        max_daily_loss = float(config.get("risk.max_daily_loss", 5000))
        
        # Check if we should halt
        should_halt, reason = self.guard.check_limits(max_daily_loss, account_size)
        
        ctx.put("drawdown_status", self.guard.get_status())
        
        if should_halt:
            # Set flag to skip strategy execution
            ctx.put("trading_halted", True)
            ctx.put("halt_reason", reason)
            logger.critical(f"TRADING HALTED: {reason}")
            
            # Clear any existing signals
            ctx.put("signals", {})
        else:
            ctx.put("trading_halted", False)
        
        return ctx
    
    def record_trade_result(self, pnl: float) -> None:
        """
        Call this after a trade closes to update P&L tracking.
        In production, this would be called by the execution engine.
        """
        self.guard.record_trade(pnl)


# Convenience function for external callers
def check_drawdown_limits(config: Config) -> tuple[bool, str, Dict]:
    """
    Quick check if trading is allowed.
    
    Returns:
        (is_halted, reason, status_dict)
    """
    guard = DrawdownGuard()
    account_size = float(config.get("risk.account_size", 100000))
    max_daily_loss = float(config.get("risk.max_daily_loss", 5000))
    
    halted, reason = guard.check_limits(max_daily_loss, account_size)
    return halted, reason, guard.get_status()
