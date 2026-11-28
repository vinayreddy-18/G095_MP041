"""
tests/test_clean_data.py  --  Unit tests for src/clean_data.clean_train
"""

import pandas as pd

from src.clean_data import clean_train


def test_clean_train_fixes_all_known_issues():
    raw = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-01-10",
                "distance_km": 3500.0,  # Market unit mixup (metres)
                "wait_min": 5.0,
                "passengers": 1,
                "hour": 10,
                "luggage_bags": 0,
                "fuel_price_rs": 100.0,
                "booking": "app",
                "zone": "Market",
                "fare_paid_receipt_rs": 80.0,
                "fare_rs": 80.0,
            },
            # Exact duplicate of R1
            {
                "record_id": "R1",
                "date": "2026-01-10",
                "distance_km": 3500.0,
                "wait_min": 5.0,
                "passengers": 1,
                "hour": 10,
                "luggage_bags": 0,
                "fuel_price_rs": 100.0,
                "booking": "app",
                "zone": "Market",
                "fare_paid_receipt_rs": 80.0,
                "fare_rs": 80.0,
            },
            {
                "record_id": "R2",
                "date": "2026-02-15",
                "distance_km": 4.0,
                "wait_min": 10.0,
                "passengers": 2,
                "hour": 14,
                "luggage_bags": 1,
                "fuel_price_rs": 102.0,
                "booking": "street",
                "zone": "Outskirts",
                "fare_paid_receipt_rs": 150.0,
                "fare_rs": 1500.0,  # Target typo (>1000, 10x too large)
            },
            {
                "record_id": "R3",
                "date": "2026-03-30",  # Stuck sensor period (2026-03-26..2026-04-09)
                "distance_km": 2.0,
                "wait_min": 4.0,
                "passengers": 1,
                "hour": 9,
                "luggage_bags": 0,
                "fuel_price_rs": 999.0,  # Stuck reading
                "booking": "stand",
                "zone": "Station Area",
                "fare_paid_receipt_rs": 60.0,
                "fare_rs": 60.0,
            },
        ]
    )

    cleaned = clean_train(raw)

    # Duplicate removed (4 -> 3 rows)
    assert len(cleaned) == 3

    # Leaking column dropped
    assert "fare_paid_receipt_rs" not in cleaned.columns

    # Market distance divided by 1000
    r1 = cleaned[cleaned["record_id"] == "R1"].iloc[0]
    assert r1["distance_km"] == 3.5

    # Target typo (>1000) divided by 10
    r2 = cleaned[cleaned["record_id"] == "R2"].iloc[0]
    assert r2["fare_rs"] == 150.0

    # Stuck fuel price replaced with median of non-stuck rows (median of [100.0, 102.0] = 101.0)
    r3 = cleaned[cleaned["record_id"] == "R3"].iloc[0]
    assert r3["fuel_price_rs"] == 101.0
