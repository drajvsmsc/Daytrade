from daytrade.rules import enforce_core_rules


def test_rules_enforcement():
    result = enforce_core_rules(
        has_catalyst=False,
        rel_volume=1.0,
        min_rel_volume=1.5,
        rr=1.5,
        min_rr=2.0,
        holds_overnight=True,
    )
    assert not result.passed
    assert len(result.reasons) >= 3
