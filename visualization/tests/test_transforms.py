import polars as pl
from visdash.transforms import (
    listings_to_df,
    compute_baseline_stats,
    reference_pps,
    robust_norm,
    load_baseline
)

def test_listings_to_df_basic():
    sample = [
        {"price": 300000, "sqft": 1500, "state": "FL", "city": "Miami"},
        {"price": 450000, "sqft": 2000, "state": "CA", "city": "LA"},
    ]
    df = listings_to_df(sample)
    assert isinstance(df, pl.DataFrame)
    assert df.height == 2
    assert "price" in df.columns
    assert "sqft" in df.columns


def test_compute_baseline_stats_structure():
    listings = [
        {"price": 400000, "sqft": 2000, "bed": 3, "bath": 2, "state": "FL", "city": "Miami"},
        {"price": 600000, "sqft": 2500, "bed": 4, "bath": 3, "state": "FL", "city": "Miami"},
    ]
    df = listings_to_df(listings)
    baseline = compute_baseline_stats(df)

    assert "feature_stats" in baseline
    assert "pps_by_state" in baseline
    assert "pps_by_city" in baseline
    assert baseline["pps_overall"] > 0


def test_reference_pps_priority():
    baseline = {
        "pps_overall": 200,
        "pps_by_state": {"Florida": 250},
        "pps_by_city": {"Florida|Miami": 300}
    }
    assert reference_pps(baseline, "Florida", "Miami") == 300
    assert reference_pps(baseline, "Florida", None) == 250
    assert reference_pps(baseline, None, None) == 200


def test_robust_norm_midpoint():
    stats = {"median": 10, "iqr": 2}
    assert abs(robust_norm(10, stats)) < 1e-6
    assert abs(robust_norm(12, stats) - 1) < 1e-6
    assert abs(robust_norm(8, stats) + 1) < 1e-6


def test_load_baseline_runs():
    baseline = load_baseline()
    assert "feature_stats" in baseline
    assert "pps_by_state" in baseline
    assert "pps_by_state" in baseline
    assert "pps_by_zip" in baseline

def test_reference_pps_zip_priority():
    baseline = {
        "pps_overall": 200,
        "pps_by_state": {"FL": 250},
        "pps_by_city": {"FL|Miami": 300},
        "pps_by_zip": {"33101": 500}
    }

    assert reference_pps(baseline, "FL", "Miami", zip="33101") == 500