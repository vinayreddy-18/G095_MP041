"""
src/predict_holdout.py  --  Generate holdout predictions with @champion model
G095 MP041 (Auto-Rickshaw Fare, Indore)

Usage:
    python -m src.predict_holdout
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.common import (
    FEATURES,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    load_clean_train,
    load_holdout,
    load_later,
)


def inspect_holdout_distributions(
    holdout: pd.DataFrame,
    train_clean: pd.DataFrame,
    later: pd.DataFrame,
) -> None:
    """Print distribution comparisons and check for train-like data issues."""
    print("\n=== Holdout Feature Distribution Comparison ===")
    for col in ["wait_min", "distance_km", "fuel_price_rs"]:
        print(f"\n[{col}]")
        for label, df in [("train_clean", train_clean), ("later", later), ("holdout", holdout)]:
            s = df[col]
            print(
                f"  {label:<12s}: mean={s.mean():.4f}, min={s.min():.4f}, max={s.max():.4f}"
            )

    for col in ["zone", "booking"]:
        print(f"\n[{col}] value_counts:")
        for label, df in [("train_clean", train_clean), ("later", later), ("holdout", holdout)]:
            vc = df[col].value_counts().to_dict()
            print(f"  {label:<12s}: {vc}")

    # Check for potential data quality issues (report only, do NOT fix)
    print("\n=== Holdout Data Quality Checks (Report Only) ===")
    market_dist_max = holdout.loc[holdout["zone"] == "Market", "distance_km"].max()
    print(f"  Market max distance_km: {market_dist_max:.4f} (unit mixup check: >100?)")

    wait_gt_50 = int((holdout["wait_min"] > 50).sum())
    print(f"  wait_min > 50 count:    {wait_gt_50}")

    fuel_lt_45 = int((holdout["fuel_price_rs"] < 45).sum())
    print(f"  fuel_price_rs < 45:     {fuel_lt_45}")

    # Check for stuck fuel_price_rs (same value across many consecutive dates)
    daily_fuel = holdout.groupby("date")["fuel_price_rs"].agg(["nunique", "count", "first"])
    stuck_days = daily_fuel[(daily_fuel["nunique"] == 1) & (daily_fuel["count"] > 1)]
    print(f"  Dates with constant fuel_price_rs (>1 row): {len(stuck_days)}")

    train_zones = set(train_clean["zone"].unique())
    train_bookings = set(train_clean["booking"].unique())
    unk_zones = set(holdout["zone"].unique()) - train_zones
    unk_bookings = set(holdout["booking"].unique()) - train_bookings
    print(f"  Unknown zones:          {sorted(unk_zones)}")
    print(f"  Unknown bookings:       {sorted(unk_bookings)}")


def run_predict_holdout(
    output_path: str = "predictions/holdout_predictions.csv",
) -> pd.DataFrame:
    """Load @champion, predict holdout_features.csv, validate and save CSV."""
    holdout = load_holdout()
    train_clean = load_clean_train()
    later = load_later()

    inspect_holdout_distributions(holdout, train_clean, later)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@champion"
    print(f"\nLoading champion model from: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    preds = model.predict(holdout[FEATURES])
    preds = np.asarray(preds, dtype=float)

    out_df = pd.DataFrame(
        {
            "record_id": holdout["record_id"].values,
            "prediction": np.round(preds, 4),
        }
    )

    # Strict validation checks (fail loudly)
    assert list(out_df.columns) == ["record_id", "prediction"], (
        f"Unexpected columns: {list(out_df.columns)}"
    )
    assert len(out_df) == 250, f"Expected 250 rows, got {len(out_df)}"
    assert not out_df["prediction"].isna().any(), "Predictions contain NaN!"
    assert np.isfinite(out_df["prediction"]).all(), "Predictions contain Inf!"
    assert (out_df["prediction"] >= 0).all(), "Predictions contain negative values!"
    assert not out_df["record_id"].duplicated().any(), "Duplicate record_ids found!"
    assert (out_df["record_id"].values == holdout["record_id"].values).all(), (
        "record_id order or values do not match holdout_features.csv!"
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"\nSaved {len(out_df)} predictions to {output_path}")
    print(
        f"Prediction summary -> mean={out_df['prediction'].mean():.2f}, "
        f"min={out_df['prediction'].min():.2f}, max={out_df['prediction'].max():.2f}"
    )
    return out_df


if __name__ == "__main__":
    run_predict_holdout()
