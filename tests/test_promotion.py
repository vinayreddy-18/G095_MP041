"""
tests/test_promotion.py  --  Unit tests for src/promote.should_promote
"""

from src.promote import should_promote


def test_should_promote_below_threshold_returns_false():
    # 4.9% improvement (< 5.0% threshold) -> False
    assert should_promote(mae_v1=100.0, mae_v2=95.1) is False


def test_should_promote_exact_threshold_returns_true():
    # Exactly 5.0% improvement -> True
    assert should_promote(mae_v1=100.0, mae_v2=95.0) is True


def test_should_promote_negative_improvement_returns_false():
    # v2 worse than v1 -> False
    assert should_promote(mae_v1=50.0, mae_v2=55.0) is False


def test_should_promote_zero_or_negative_v1_mae_returns_false():
    # Guard against division by zero / invalid baseline MAE
    assert should_promote(mae_v1=0.0, mae_v2=0.0) is False
    assert should_promote(mae_v1=-1.0, mae_v2=0.0) is False
