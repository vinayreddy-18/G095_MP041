"""
src/common.py  --  Shared constants and data-loading helpers
G095 MP041 (Auto-Rickshaw Fare, Indore)

Import these in every Stage-4 script so paths, feature lists, and
cleaning logic stay in one place.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from src.config import PARAMS

from src.clean_data import clean_train

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

#: The 8 request features used by the prediction API and all models.
FEATURES: list[str] = [
    "distance_km",
    "wait_min",
    "passengers",
    "hour",
    "luggage_bags",
    "fuel_price_rs",
    "booking",
    "zone",
]

#: Regression target.
TARGET: str = "fare_rs"

#: Categorical columns (one-hot encoded by the pipeline).
CATEGORICAL_FEATURES: list[str] = ["booking", "zone"]

# Default file paths (relative to the project root)
TRAIN_CSV: str = PARAMS["paths"]["train"]
LATER_CSV: str = PARAMS["paths"]["later"]
HOLDOUT_CSV: str = PARAMS["paths"]["holdout"]
MLFLOW_TRACKING_URI: str = PARAMS["mlflow"]["tracking_uri"]
REGISTERED_MODEL_NAME: str = PARAMS["mlflow"]["registered_model_name"]


# ---------------------------------------------------------------------------
# Data-loading helpers
# ---------------------------------------------------------------------------

def load_clean_train(path: str = TRAIN_CSV) -> pd.DataFrame:
    """Load raw train.csv and apply the standard cleaning pipeline.

    Returns:
        Cleaned DataFrame with FEATURES + TARGET columns (plus record_id, date).
    """
    raw = pd.read_csv(path)
    return clean_train(raw)


def load_later(path: str = LATER_CSV) -> pd.DataFrame:
    """Load later.csv (already clean per PROBLEM.md §3).

    Returns:
        DataFrame as-is (no cleaning applied).
    """
    return pd.read_csv(path)


def load_holdout(path: str = HOLDOUT_CSV) -> pd.DataFrame:
    """Load holdout_features.csv (no target column).

    Returns:
        DataFrame with FEATURES columns (plus record_id, date).
    """
    return pd.read_csv(path)
