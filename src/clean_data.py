
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Reusable cleaning function (identical logic to the original script block)
# ---------------------------------------------------------------------------

def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps to a raw train DataFrame.

    Steps (unchanged from original script):
      1. Drop duplicate rows.
      2. Fix distance unit in Market zone (metres → km, divide by 1000).
      3. Fix target typos: fare_rs > 1000 divided by 10.
      4. Replace stuck fuel-price sensor readings (2026-03-26 to 2026-04-09)
         with the median of non-stuck rows.
      5. Drop the leaking column fare_paid_receipt_rs.

    Args:
        df: Raw DataFrame as loaded from train.csv.

    Returns:
        Cleaned copy of the DataFrame.
    """
    df = df.copy()

    # 1. Remove duplicate rows
    df = df.drop_duplicates()

    # 2. Correct distance units in Market zone
    market = df["zone"] == "Market"
    df.loc[market, "distance_km"] = df.loc[market, "distance_km"] / 1000

    # 3. Correct target values typed 10 times too large
    typos = df["fare_rs"] > 1000
    df.loc[typos, "fare_rs"] = df.loc[typos, "fare_rs"] / 10

    # 4. Handle stuck fuel-price readings
    stuck = df["date"].between("2026-03-26", "2026-04-09")
    median_fuel = df.loc[~stuck, "fuel_price_rs"].median()
    df.loc[stuck, "fuel_price_rs"] = median_fuel

    # 5. Remove the leaking receipt column
    if "fare_paid_receipt_rs" in df.columns:
        df = df.drop(columns=["fare_paid_receipt_rs"])

    return df


# ---------------------------------------------------------------------------
# Script entry point — behaviour identical to the original script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Read original dataset
    raw = pd.read_csv("data/raw/train.csv")
    print("Original rows:", len(raw))

    df = clean_train(raw)

    # Save cleaned data separately
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/train_clean.csv", index=False)

    print("Cleaned rows:", len(df))
    print("Duplicate rows remaining:", df.duplicated().sum())
    print("Maximum distance:", df["distance_km"].max())
    print("Maximum fare:", df["fare_rs"].max())
    print("Cleaned dataset saved successfully!")
