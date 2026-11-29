"""
src/fill_findings.py  --  Populate Stage 4 monitoring fields in findings.yaml
G095 MP041 (Auto-Rickshaw Fare, Indore)

Reads reports/psi.csv, reports/v1_mae_by_zone.csv,
reports/retrain_comparison.json, and reports/promotion_decision.json,
and updates only the Stage 4 fields in findings.yaml (preserving all
existing keys, comments, Stage 1 values, and tracking.best_run_id).

Usage:
    python -m src.fill_findings
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml


def _replace_yaml_scalar(text: str, key: str, value_str: str) -> str:
    """Replace `  key: <old>` (preserving optional inline comment) in-place."""
    pattern = re.compile(
        rf"^([ \t]*{re.escape(key)}:[ \t]*)([^#\r\n]*?)([ \t]*(?:#.*)?)$",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if not match:
        raise KeyError(f"Key '{key}' not found in findings.yaml")
    return pattern.sub(rf"\g<1>{value_str}\g<3>", text, count=1)


def run_fill_findings(
    findings_path: str = "reports/findings.yaml",
    psi_path: str = "reports/psi.csv",
    mae_zone_path: str = "reports/v1_mae_by_zone.csv",
    retrain_path: str = "reports/retrain_comparison.json",
    promo_path: str = "reports/promotion_decision.json",
) -> None:
    """Update Stage 4 fields in findings.yaml from generated reports."""
    psi_df = pd.read_csv(psi_path)
    mae_df = pd.read_csv(mae_zone_path)
    with open(retrain_path, "r", encoding="utf-8") as fh:
        retrain = json.load(fh)
    with open(promo_path, "r", encoding="utf-8") as fh:
        promo = json.load(fh)

    psi_map = {str(r["column"]): round(float(r["psi"]), 4) for _, r in psi_df.iterrows()}
    request_psi_cols = [
        "distance_km",
        "wait_min",
        "passengers",
        "hour",
        "luggage_bags",
        "fuel_price_rs",
    ]
    most_drifted_feature = max(request_psi_cols, key=lambda c: psi_map[c])

    zone_rows = mae_df[mae_df["zone"] != "_overall_"]
    zone_map = {str(r["zone"]): round(float(r["mae"]), 4) for _, r in zone_rows.iterrows()}
    worst_zone = max(zone_map, key=lambda z: zone_map[z])

    text = Path(findings_path).read_text(encoding="utf-8")

    # Update champion_version from promotion_decision.json (do NOT touch best_run_id)
    text = _replace_yaml_scalar(
        text, "champion_version", str(int(promo["champion_version_after"]))
    )

    # Update PSI per numeric request feature
    for col in request_psi_cols:
        text = _replace_yaml_scalar(text, col, f"{psi_map[col]:.4f}")

    text = _replace_yaml_scalar(text, "most_drifted_feature", f'"{most_drifted_feature}"')

    # Update MAE by zone
    for zone_name in ["Station Area", "Market", "Outskirts"]:
        text = _replace_yaml_scalar(text, f"'{zone_name}'", f"{zone_map[zone_name]:.4f}")

    text = _replace_yaml_scalar(text, "worst_served_group", f'"{worst_zone}"')
    text = _replace_yaml_scalar(text, "mae_v1_on_check", f"{float(retrain['mae_v1_on_check']):.4f}")
    text = _replace_yaml_scalar(text, "mae_v2_on_check", f"{float(retrain['mae_v2_on_check']):.4f}")
    text = _replace_yaml_scalar(text, "decision", f'"{promo["decision"]}"')

    # Validate resulting YAML parses cleanly
    parsed = yaml.safe_load(text)
    assert parsed["monitoring"]["most_drifted_feature"] == most_drifted_feature
    assert parsed["monitoring"]["worst_served_group"] == worst_zone
    assert parsed["monitoring"]["decision"] == promo["decision"]
    assert parsed["tracking"]["champion_version"] == int(promo["champion_version_after"])

    Path(findings_path).write_text(text, encoding="utf-8")
    print(f"Updated {findings_path} from reports/ successfully.")


if __name__ == "__main__":
    run_fill_findings()
