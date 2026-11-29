"""
src/evaluate_later.py  --  Evaluate v1 on later.csv, MAE per zone
G095 MP041 (Auto-Rickshaw Fare, Indore)

Usage:
    python -m src.evaluate_later

Loads the registered v1 model from MLflow (by explicit version 1 or
the @champion alias if it points at v1), predicts on later.csv using
only the 8 request features, and reports overall + per-zone MAE.
Saves results to reports/v1_mae_by_zone.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.common import (
    FEATURES as FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    TARGET as TARGET_COLUMN,
    load_later,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_VERSION = 1  # explicit v1; falls back to @champion if it also points here


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_evaluate_later(
    later_path: str = "data/raw/later.csv",
    output_path: str = "reports/v1_mae_by_zone.csv",
) -> pd.DataFrame:
    """Load v1 from the registry, predict on later.csv, compute MAE by zone.

    Args:
        later_path:  Path to later.csv (already clean).
        output_path: Where to write the per-zone MAE CSV.

    Returns:
        DataFrame with columns [zone, mae, count] plus an overall row.
    """
    # --- MLflow setup ---
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()

    # Load model: try explicit version 1 first; use @champion as a cross-check.
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{MODEL_VERSION}"
    print(f"Loading model from: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    # Confirm champion alias also points at v1 (informational only)
    try:
        champion_mv = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME, "champion"
        )
        if int(champion_mv.version) != MODEL_VERSION:
            print(
                f"WARNING: @champion points at version {champion_mv.version}, "
                f"not version {MODEL_VERSION}.  Evaluating explicit v1 as requested."
            )
        else:
            print(f"@champion confirmed: version {champion_mv.version}")
    except Exception as exc:
        print(f"Could not check @champion alias: {exc}")

    # --- Load data (via shared helper) ---
    later = load_later(later_path)
    print(f"Loaded later.csv: {later.shape[0]} rows")

    if TARGET_COLUMN not in later.columns:
        raise ValueError(
            f"later.csv is missing target column '{TARGET_COLUMN}'. "
            "Cannot compute MAE."
        )
    if "zone" not in later.columns:
        raise ValueError("later.csv is missing 'zone' column.")

    # Verify all feature columns are present
    missing_features = [c for c in FEATURE_COLUMNS if c not in later.columns]
    if missing_features:
        raise ValueError(f"later.csv is missing feature columns: {missing_features}")

    X_later = later[FEATURE_COLUMNS]
    y_later = later[TARGET_COLUMN]

    # --- Predict ---
    preds = model.predict(X_later)

    # --- Overall MAE ---
    overall_mae = mean_absolute_error(y_later, preds)
    print(f"\nOverall MAE on later.csv: {overall_mae:.4f} Rs")

    # --- Per-zone MAE ---
    later_eval = later[["zone", TARGET_COLUMN]].copy()
    later_eval["prediction"] = preds
    later_eval["abs_error"] = (later_eval[TARGET_COLUMN] - later_eval["prediction"]).abs()

    zone_stats = (
        later_eval.groupby("zone", sort=True)
        .agg(mae=("abs_error", "mean"), count=("abs_error", "count"))
        .reset_index()
    )
    zone_stats["mae"] = zone_stats["mae"].round(4)

    # Overall row
    overall_row = pd.DataFrame(
        [{"zone": "_overall_", "mae": round(overall_mae, 4), "count": len(later)}]
    )
    result = pd.concat([zone_stats, overall_row], ignore_index=True)

    # --- Save ---
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"\nMAE by zone saved to: {output_path}")

    # --- Report ---
    print("\nMAE by zone:")
    print(zone_stats.to_string(index=False))

    worst_zone = zone_stats.loc[zone_stats["mae"].idxmax(), "zone"]
    worst_mae = zone_stats["mae"].max()
    print(f"\nWorst-served zone: '{worst_zone}' (MAE={worst_mae:.4f} Rs)")

    return result


if __name__ == "__main__":
    run_evaluate_later()
