"""
src/rebuild_v1.py  --  Rebuild and register v1 model idempotently.
G095 MP041 (Auto-Rickshaw Fare, Indore)

Exactly reproduces the original train_model.py run:
  - RandomForestRegressor(n_estimators=100, random_state=42)
  - 80/20 train/val split with random_state=42
  - OneHotEncoder for booking, zone
  - Logs data_sha256, n_estimators, random_state, validation_mae
  - Deletes any existing G095_MP041_Fare_Model registered model so version
    numbering restarts at 1, registers v1, and sets alias @champion -> 1
  - Saves models/model.joblib

Usage (from project root):
    python -m src.rebuild_v1
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import sqlalchemy as sa
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.common import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    TARGET,
    load_clean_train,
)

# ---------------------------------------------------------------------------
# Constants matching the original train_model.py exactly
# ---------------------------------------------------------------------------

N_ESTIMATORS = 100
RANDOM_STATE = 42
TEST_SIZE = 0.2
TRAIN_CSV_PATH = "data/raw/train.csv"
MODEL_JOBLIB_PATH = Path("models/model.joblib")
MLFLOW_DB_BAK = Path("mlflow.db.bak")
MLFLOW_DB = Path("mlflow.db")


def _ensure_local_artifact_locations() -> None:
    """Point experiment artifact_location in mlflow.db to local mlruns/<id>."""
    if not MLFLOW_DB.exists():
        return
    engine = sa.create_engine(MLFLOW_TRACKING_URI)
    with engine.begin() as conn:
        rows = conn.execute(
            sa.text("SELECT experiment_id, artifact_location FROM experiments")
        ).fetchall()
        for exp_id, loc in rows:
            expected_loc = str(Path("mlruns") / str(exp_id))
            if loc != expected_loc:
                conn.execute(
                    sa.text(
                        "UPDATE experiments SET artifact_location = :loc "
                        "WHERE experiment_id = :eid"
                    ),
                    {"loc": expected_loc, "eid": exp_id},
                )


def rebuild_v1() -> None:
    """Ensure local artifacts, reset registered model, train & register v1."""

    # --- Backup mlflow.db if no backup exists yet ---
    if MLFLOW_DB.exists() and not MLFLOW_DB_BAK.exists():
        shutil.copy2(MLFLOW_DB, MLFLOW_DB_BAK)
        print(f"Backed up mlflow.db -> {MLFLOW_DB_BAK}")

    # --- Ensure artifact_location points to local mlruns/ ---
    _ensure_local_artifact_locations()

    # --- Load & clean training data ---
    df = load_clean_train(TRAIN_CSV_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_train)},  Validation rows: {len(X_val)}")

    # --- Build the same pipeline as train_model.py ---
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
    model = Pipeline(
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
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    print(f"Validation MAE: {round(mae, 5)} Rs")

    # --- Compute data hash (SHA-256 of original train.csv) ---
    with open(TRAIN_CSV_PATH, "rb") as fh:
        data_sha256 = hashlib.sha256(fh.read()).hexdigest()

    # --- MLflow tracking & reset registered model so version restarts at 1 ---
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("G095_MP041")
    client = MlflowClient()

    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
        client.delete_registered_model(REGISTERED_MODEL_NAME)
        print(f"Deleted existing registered model '{REGISTERED_MODEL_NAME}'")
    except Exception:
        pass

    with mlflow.start_run(run_name="RandomForest_100_v1") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_metric("validation_mae", mae)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="fare_model",
            registered_model_name=REGISTERED_MODEL_NAME,
            serialization_format="cloudpickle",
        )
        new_version = str(model_info.registered_model_version)
        print(f"Registered version: {new_version}")

    # --- Assign @champion alias to version 1 ---
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=new_version,
    )
    print(f"@champion alias set -> version {new_version}")

    # --- Verify registry state & loading ---
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    assert len(versions) == 1, f"Expected 1 version, got {len(versions)}"
    assert str(versions[0].version) == "1", f"Expected version 1, got {versions[0].version}"
    champ_mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert str(champ_mv.version) == "1", f"Expected @champion=1, got {champ_mv.version}"
    loaded = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")
    loaded_mae = mean_absolute_error(y_val, loaded.predict(X_val))
    print(f"Verified @champion loads cleanly (val MAE={loaded_mae:.5f} Rs)")

    # --- Also save to models/model.joblib for the FastAPI service ---
    MODEL_JOBLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_JOBLIB_PATH)
    print(f"Saved {MODEL_JOBLIB_PATH} ({MODEL_JOBLIB_PATH.stat().st_size} bytes)")

    # --- Summary ---
    print("\n--- v1 rebuild complete ---")
    print(f"  run_id:         {run.info.run_id}")
    print(f"  registered ver: {new_version}")
    print(f"  validation_mae: {round(mae, 5)}")
    print(f"  data_sha256:    {data_sha256}")


if __name__ == "__main__":
    rebuild_v1()
