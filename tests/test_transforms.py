# tests/test_transforms.py
import pandas as pd
from visdash.transforms import apply_filters, compute_kpis, compute_trend_df

def _toy_df():
    return pd.DataFrame({
        "state": ["FL","FL","CA","CA"],
        "price": [100_000, 2_000_000, 300_000, 5_000_000],
        "bed":   [2, 3, 2, 5],
        "bath":  [1, 2, 1, 4],
        "sqft":  [900, 1800, 1200, 4000],
        "city": ["A","A","B","B"],
        "zip_code": ["11111","11111","22222","22222"],
        "status": ["for_sale"]*4,
        "population": [1,2,3,4],
    })

def test_apply_filters_inclusive():
    df = _toy_df()
    dff = apply_filters(df, ["CA"], [300_000, 5_000_000], 2)
    assert len(dff) == 2
    assert dff["price"].min() == 300_000
    assert dff["price"].max() == 5_000_000

def test_kpis_and_trend():
    df = _toy_df()
    k = compute_kpis(df)
    assert k["count"] == 4 and k["median_price"] > 0
    trend = compute_trend_df(df, bins=2)
    assert set(trend.columns) == {"sqft", "price"}