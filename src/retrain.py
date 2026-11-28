"""
src/retrain.py  --  Retrain v2 on cleaned train.csv + first 70% of later.csv
G095 MP041 (Auto-Rickshaw Fare, Indore)

Usage:
    python -m src.retrain
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.common import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    TARGET,
    TRAIN_CSV,
    load_clean_train,
    load_later,
)

N_ESTIMATORS = 100
RANDOM_STATE = 42
EXPERIMENT_NAME = "G095_MP041"


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            )
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=N_ESTIMATORS,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _zone_mae(df: pd.DataFrame, y_true: pd.Series, y_pred) -> dict[str, dict[str, float | int]]:
    eval_df = pd.DataFrame(
        {"zone": df["zone"].values, "abs_err": (y_true.values - y_pred).__abs__()}
    )
    out: dict[str, dict[str, float | int]] = {}
    for zone, grp in eval_df.groupby("zone", sort=True):
        out[str(zone)] = {
            "mae": round(float(grp["abs_err"].mean()), 4),
            "count": int(len(grp)),
        }
    return out


def run_retrain(
    output_path: str = "reports/retrain_comparison.json",
) -> dict:
    """Retrain v2 on train_clean + first 70% of sorted later.csv, compare on last 30%."""
    train_clean = load_clean_train()
    later = load_later()

    # Sort later.csv by date ascending (stable, ties broken by record_id)
    later_sorted = later.sort_values(["date", "record_id"], kind="mergesort").reset_index(
        drop=True
    )

    split_idx = int(len(later_sorted) * 0.70)
    later_train = later_sorted.iloc[:split_idx].copy()
    later_eval = later_sorted.iloc[split_idx:].copy()

    print(
        f"train_clean: {len(train_clean)} rows "
        f"({train_clean['date'].min()} to {train_clean['date'].max()})"
    )
    print(
        f"later_train (first 70%): {len(later_train)} rows "
        f"({later_train['date'].min()} to {later_train['date'].max()})"
    )
    print(
        f"later_eval  (last 30%):  {len(later_eval)} rows "
        f"({later_eval['date'].min()} to {later_eval['date'].max()})"
    )

    # Combine ALL cleaned train.csv + first 70% of later.csv
    v2_train_df = pd.concat([train_clean, later_train], ignore_index=True)

    # Assert zero record_id overlap between v2 training rows and evaluation rows
    train_ids = set(v2_train_df["record_id"])
    eval_ids = set(later_eval["record_id"])
    overlap = train_ids & eval_ids
    assert not overlap, f"Data leakage! Overlapping record_ids: {sorted(overlap)[:5]}"

    X_train_v2 = v2_train_df[FEATURES]
    y_train_v2 = v2_train_df[TARGET]
    X_eval = later_eval[FEATURES]
    y_eval = later_eval[TARGET]

    # Train v2
    v2_model = _build_pipeline()
    v2_model.fit(X_train_v2, y_train_v2)

    # Load v1 explicitly from MLflow registry
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    v1_model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/1")

    preds_v1 = v1_model.predict(X_eval)
    preds_v2 = v2_model.predict(X_eval)

    mae_v1 = float(mean_absolute_error(y_eval, preds_v1))
    mae_v2 = float(mean_absolute_error(y_eval, preds_v2))

    zone_v1 = _zone_mae(later_eval, y_eval, preds_v1)
    zone_v2 = _zone_mae(later_eval, y_eval, preds_v2)

    print(f"\nLast 30% overall MAE -> v1: {mae_v1:.4f} Rs | v2: {mae_v2:.4f} Rs")
    print("\nLast 30% MAE by zone (informational):")
    print(f"{'Zone':<15} {'Count':>5} {'v1 MAE':>10} {'v2 MAE':>10}")
    for z in sorted(zone_v1.keys()):
        print(
            f"{z:<15} {zone_v1[z]['count']:>5} "
            f"{zone_v1[z]['mae']:>10.4f} {zone_v2[z]['mae']:>10.4f}"
        )

    # Idempotency: if version 2 already exists, delete only version 2
    try:
        client.get_model_version(REGISTERED_MODEL_NAME, "2")
        client.delete_model_version(REGISTERED_MODEL_NAME, "2")
        print(f"Deleted existing version 2 of '{REGISTERED_MODEL_NAME}' for clean re-run")
    except Exception:
        pass

    with open(TRAIN_CSV, "rb") as fh:
        data_sha256 = hashlib.sha256(fh.read()).hexdigest()

    with mlflow.start_run(run_name="RandomForest_100_v2") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("train_clean_rows", len(train_clean))
        mlflow.log_param("later_train_rows", len(later_train))
        mlflow.log_param("later_eval_rows", len(later_eval))
        mlflow.log_param("v2_total_train_rows", len(v2_train_df))
        mlflow.log_param("later_train_date_range", f"{later_train['date'].min()}..{later_train['date'].max()}")
        mlflow.log_param("later_eval_date_range", f"{later_eval['date'].min()}..{later_eval['date'].max()}")
        mlflow.log_metric("mae_last30_v1", mae_v1)
        mlflow.log_metric("mae_last30_v2", mae_v2)

        model_info = mlflow.sklearn.log_model(
            sk_model=v2_model,
            name="fare_model",
            registered_model_name=REGISTERED_MODEL_NAME,
            serialization_format="cloudpickle",
        )
        reg_ver = str(model_info.registered_model_version)
        assert reg_ver == "2", f"Expected registered version 2, got {reg_ver}"
        print(f"\nLogged run {run.info.run_id} and registered as version {reg_ver}")

    comparison = {
        "v2_run_id": run.info.run_id,
        "v2_version": 2,
        "train_clean_rows": len(train_clean),
        "later_train_rows": len(later_train),
        "later_eval_rows": len(later_eval),
        "v2_total_train_rows": len(v2_train_df),
        "later_train_date_range": [str(later_train["date"].min()), str(later_train["date"].max())],
        "later_eval_date_range": [str(later_eval["date"].min()), str(later_eval["date"].max())],
        "mae_v1_on_check": round(mae_v1, 4),
        "mae_v2_on_check": round(mae_v2, 4),
        "zone_mae_v1": zone_v1,
        "zone_mae_v2": zone_v2,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)
    print(f"Saved comparison to {output_path}")
    return comparison


if __name__ == "__main__":
    run_retrain()
