"""
tests/test_drift.py  --  Unit tests for src/drift.py
G095 MP041 (Auto-Rickshaw Fare, Indore)

Tests:
  1. PSI of identical data is ~0 (within floating-point tolerance).
  2. PSI of clearly shifted data is large (> 0.25 = "major").
  3. No NaN or Inf when a bin is empty (epsilon prevents log(0)).

All tests use small synthetic arrays; no CSV files are needed.
"""

import math
import numpy as np
import pytest

from src.drift import psi


# ---------------------------------------------------------------------------
# Test 1: PSI of identical distributions ≈ 0
# ---------------------------------------------------------------------------

def test_psi_identical_distributions_is_near_zero():
    """When expected == actual, PSI must be (near) zero."""
    rng = np.random.default_rng(0)
    data = rng.normal(loc=50.0, scale=10.0, size=500)
    result = psi(expected=data, actual=data, bins=10)
    # Allow a small positive value due to epsilon rounding, but it must be tiny
    assert result >= 0.0, "PSI must be non-negative"
    assert result < 0.05, f"PSI of identical data should be ~0, got {result:.6f}"


# ---------------------------------------------------------------------------
# Test 2: PSI of clearly shifted data is large (> 0.25)
# ---------------------------------------------------------------------------

def test_psi_shifted_distribution_is_large():
    """A large distributional shift must yield PSI > 0.25 (major drift)."""
    rng = np.random.default_rng(42)
    expected = rng.normal(loc=0.0, scale=1.0, size=400)
    # Shift mean by 5 standard deviations — clearly different distribution
    actual = rng.normal(loc=5.0, scale=1.0, size=400)
    result = psi(expected=expected, actual=actual, bins=10)
    assert result > 0.25, (
        f"Strongly shifted data should yield PSI > 0.25, got {result:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 3: No NaN / Inf when bins are empty (epsilon protects log(0))
# ---------------------------------------------------------------------------

def test_psi_no_nan_or_inf_with_empty_bins():
    """PSI must never return NaN or Inf, even when some bins are empty."""
    rng = np.random.default_rng(7)
    # Narrow expected distribution
    expected = rng.normal(loc=0.0, scale=0.1, size=200)
    # Actual values far outside the training range → many training bins empty in actual
    actual = rng.normal(loc=100.0, scale=0.1, size=200)
    result = psi(expected=expected, actual=actual, bins=10)
    assert not math.isnan(result), "PSI must not be NaN"
    assert not math.isinf(result), "PSI must not be Inf"
    assert result >= 0.0, "PSI must be non-negative"
