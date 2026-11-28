"""
tests/test_holdout_output.py  --  Validate predictions/holdout_predictions.csv format
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HOLDOUT_PRED_PATH = Path("predictions/holdout_predictions.csv")


def test_holdout_predictions_format():
    if not HOLDOUT_PRED_PATH.exists():
        pytest.skip("predictions/holdout_predictions.csv not present (expected in CI)")

    df = pd.read_csv(HOLDOUT_PRED_PATH)
    assert list(df.columns) == ["record_id", "prediction"]
    assert len(df) == 250
    assert not df["record_id"].duplicated().any()
    assert not df["prediction"].isna().any()
    assert np.isfinite(df["prediction"]).all()
    assert (df["prediction"] >= 0).all()
