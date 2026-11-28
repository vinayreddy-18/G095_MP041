"""
src/promote.py  --  Apply client promotion rule for v2 vs v1
G095 MP041 (Auto-Rickshaw Fare, Indore)

Usage:
    python -m src.promote
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.common import MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME


def should_promote(mae_v1: float, mae_v2: float, threshold: float = 0.05) -> bool:
    """Return True iff v2 reduces MAE by at least `threshold` (default 5%) vs v1."""
    if mae_v1 <= 0:
        return False
    improvement = (mae_v1 - mae_v2) / mae_v1
    return improvement >= threshold - 1e-12


def run_promote(
    comparison_path: str = "reports/retrain_comparison.json",
    output_path: str = "reports/promotion_decision.json",
    threshold: float = 0.05,
) -> dict:
    """Evaluate promotion rule, update @champion alias in MLflow, save decision JSON."""
    with open(comparison_path, "r", encoding="utf-8") as fh:
        comp = json.load(fh)

    mae_v1 = float(comp["mae_v1_on_check"])
    mae_v2 = float(comp["mae_v2_on_check"])
    improvement_pct = ((mae_v1 - mae_v2) / mae_v1 * 100.0) if mae_v1 > 0 else 0.0

    promote = should_promote(mae_v1, mae_v2, threshold=threshold)
    decision = "promote" if promote else "keep"
    champion_version = 2 if promote else 1

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=str(champion_version),
    )

    result = {
        "mae_v1": round(mae_v1, 4),
        "mae_v2": round(mae_v2, 4),
        "improvement_pct": round(improvement_pct, 2),
        "threshold_pct": round(threshold * 100.0, 2),
        "decision": decision,
        "champion_version_after": champion_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("PROMOTED" if promote else "NOT PROMOTED")
    print(
        f"v1 MAE={mae_v1:.4f}, v2 MAE={mae_v2:.4f}, "
        f"improvement={improvement_pct:.2f}% -> decision='{decision}', "
        f"@champion=v{champion_version}"
    )
    print(f"Saved decision to {output_path}")
    return result


if __name__ == "__main__":
    run_promote()
