"""
src/drift.py  --  Population Stability Index monitoring
G095 MP041 (Auto-Rickshaw Fare, Indore)

Usage:
    python -m src.drift

Computes PSI for every numeric column present in both
cleaned train.csv and later.csv (10 quantile bins built from train).
Saves results to reports/psi.csv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_clean_train, load_later

# ---------------------------------------------------------------------------
# PSI core
# ---------------------------------------------------------------------------

def psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute the Population Stability Index between two distributions.

    Bin edges are built from *expected* (training) using quantile bins so that
    each bucket initially has equal probability mass.  Values in *actual* that
    fall outside the training range are clipped into the outermost bins.

    Args:
        expected: 1-D array of reference (train) values.
        actual:   1-D array of monitoring (later) values.
        bins:     Number of bins (default 10, per PROBLEM.md §7.1 / P13).
        epsilon:  Small constant added to every proportion before log() to
                  avoid log(0) when a bin is empty.

    Returns:
        PSI as a float.  Roughly: <0.1 stable, 0.1–0.25 moderate, >0.25 major.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Build quantile-based bin edges from expected (training) distribution
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(expected, quantiles)

    # Deduplicate edges that collapse (e.g., many identical values)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        # Degenerate column (constant) → PSI is 0
        return 0.0

    # Extend outer edges slightly so np.digitize clips correctly at boundaries
    bin_edges[0] -= 1e-9
    bin_edges[-1] += 1e-9

    def _proportions(arr: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(arr, bins=bin_edges)
        props = counts / len(arr)
        return props + epsilon  # avoid log(0)

    p_exp = _proportions(expected)
    p_act = _proportions(actual)

    psi_value = float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))
    return psi_value


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _label(value: float) -> str:
    if value < 0.1:
        return "stable"
    elif value <= 0.25:
        return "moderate"
    return "major"


def run_drift(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    output_path: str = "reports/psi.csv",
    bins: int = 10,
) -> pd.DataFrame:
    """Load data, compute PSI for every shared numeric column, save CSV.

    Args:
        train_path:  Path to raw train.csv (cleaning is applied inside).
        later_path:  Path to later.csv (already clean per PROBLEM.md §3).
        output_path: Where to write the PSI results CSV.
        bins:        Number of histogram bins (default 10).

    Returns:
        DataFrame with columns [column, psi, label] sorted by psi descending.
    """
    # --- Load & clean (via shared helper so preprocessing is identical) ---
    train_clean = load_clean_train(train_path)
    later = load_later(later_path)

    # --- Identify numeric columns present in both DataFrames ---
    # "numeric column" = any column with a numeric dtype (int or float).
    # Include fare_rs and fare_paid_receipt_rs if they are numeric and present.
    # Note: fare_paid_receipt_rs was DROPPED from train_clean during cleaning;
    # check later.csv independently.
    train_numeric = set(train_clean.select_dtypes(include="number").columns)
    later_numeric = set(later.select_dtypes(include="number").columns)
    shared_numeric = sorted(train_numeric & later_numeric)

    if not shared_numeric:
        raise ValueError("No shared numeric columns found between train and later.")

    # --- Compute PSI ---
    records = []
    for col in shared_numeric:
        p = psi(
            expected=train_clean[col].dropna().values,
            actual=later[col].dropna().values,
            bins=bins,
        )
        records.append({"column": col, "psi": round(p, 6), "label": _label(p)})

    result = (
        pd.DataFrame(records)
        .sort_values("psi", ascending=False)
        .reset_index(drop=True)
    )

    # --- Save ---
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"\nPSI results saved to: {output_path}")
    return result


if __name__ == "__main__":
    df = run_drift()
    print("\nPSI table (sorted by PSI descending):")
    print(df.to_string(index=False))
    most_drifted = df.iloc[0]
    print(
        f"\nMost drifted column: '{most_drifted['column']}' "
        f"(PSI={most_drifted['psi']:.4f}, {most_drifted['label']})"
    )
