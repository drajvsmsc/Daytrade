from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


RULES = [
    "Day trading is not a strategy to get rich quickly.",
    "Day trading is not easy. It is a serious business, and you should treat it as such.",
    "Day traders do not hold positions overnight.",
    "Always ask if the stock is moving with the market or due to a unique fundamental catalyst.",
    "Success in day trading comes from risk management; minimum win:lose ratio is 2:1.",
    "Your only job as a day trader is to manage risk.",
    "Retail traders trade only Stocks in Play with high relative volume and catalysts.",
    "Experienced traders take profit and get out quickly.",
    "Hollow candlesticks indicate buying pressure; filled indicate selling pressure.",
    "Indicators only indicate; they should not dictate.",
    "Profitable trading does not involve emotion.",
]


@dataclass
class RuleCheckResult:
    passed: bool
    reasons: List[str]


def enforce_core_rules(
    has_catalyst: bool,
    rel_volume: float,
    min_rel_volume: float,
    rr: float,
    min_rr: float,
    holds_overnight: bool,
) -> RuleCheckResult:
    reasons: List[str] = []
    passed = True

    if holds_overnight:
        passed = False
        reasons.append("Overnight holds are not allowed (Rule 3).")

    if not has_catalyst:
        passed = False
        reasons.append("Missing unique fundamental catalyst (Rule 4, Rule 7).")

    if rel_volume < min_rel_volume:
        passed = False
        reasons.append("Relative volume below Stocks-in-Play threshold (Rule 7).")

    if rr < min_rr:
        passed = False
        reasons.append("Reward:risk below minimum 2:1 (Rule 5).")

    return RuleCheckResult(passed=passed, reasons=reasons)
