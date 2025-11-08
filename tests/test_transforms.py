# tests/test_transforms.py
import polars as pl
from visdash.transforms import listings_to_df, apply_filters, compute_kpis, compute_trend_df

LISTINGS = [
    {"state": "Florida", "bed": 3, "bath": 2, "sqft": 1800, "price": 450000},
    {"state": "Florida", "bed": 4, "bath": 3, "sqft": 2400, "price": 600000},
    {"state": "Texas",   "bed": 3, "bath": 2, "sqft": 2000, "price": 350000},
    {"state": "California", "bed": 2, "bath": 1, "sqft": 1200, "price": 700000},
]

def test_listings_to_df():
    mock = [type("L", (), {"model_dump": (lambda _self, data=row: data)})() for row in LISTINGS]
    df = listings_to_df([l.model_dump() for l in mock])
    assert isinstance(df, pl.DataFrame)
    assert df.shape == (4, len(LISTINGS[0]))  # 4 rows, correct number of columns


def test_apply_filters_state_and_price():
    df = listings_to_df(LISTINGS)
    filtered = apply_filters(df, states=["Florida"], price_range=[400000, 600000], min_beds=None)
    assert filtered.shape[0] == 1  # Only the 450k FL home fits


def test_apply_filters_min_beds():
    df = listings_to_df(LISTINGS)
    filtered = apply_filters(df, None, None, min_beds=3)
    assert filtered.shape[0] == 3  # The California 2-bed is removed


def test_compute_kpis():
    df = listings_to_df(LISTINGS)
    k = compute_kpis(df)
    assert k["count"] == 4
    assert k["median_price"] == df.select(pl.col("price").median()).item()


def test_compute_trend_df():
    df = listings_to_df(LISTINGS)
    trend = compute_trend_df(df, bins=2)
    assert isinstance(trend, pl.DataFrame)
    assert "sqft" in trend.columns and "price" in trend.columns
    assert trend.height > 0