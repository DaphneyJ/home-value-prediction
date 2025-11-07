# tests/test_transforms.py
import polars as pl
from visdash.transforms import apply_filters, compute_kpis, compute_trend_df

def _toy_df():
    return pl.DataFrame({
        "state": ["FL","FL","CA","CA"],
        "price": [100_000, 2_000_000, 300_000, 5_000_000],
        "bed":   [2, 3, 2, 5],
        "bath":  [1, 2, 1, 4],
        "sqft":  [900, 1800, 1200, 4000],
        "city": ["A","A","B","B"],
        "population": [1,2,3,4],
        "lot_sqft": [5000,6000,7000,8000],
        "bed_x_bath": [2,6,2,20],
        "bath_per_bed": [0.5,0.67,0.5,0.8],
    })

def test_apply_filters_inclusive():
    df = _toy_df()
    dff = apply_filters(df, ["CA"], [300_000, 5_000_000], 2)
    assert dff.height == 2
    assert dff.select(pl.col("price").min()).item() == 300_000
    assert dff.select(pl.col("price").max()).item() == 5_000_000

def test_kpis_and_trend():
    df = _toy_df()
    k = compute_kpis(df)
    assert k["count"] == 4
    assert k["median_price"] > 0

    trend = compute_trend_df(df, bins=2)
    assert list(trend.columns) == ["sqft", "price"]
    assert trend.height > 0