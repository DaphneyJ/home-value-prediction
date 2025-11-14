# visdash/transforms.py
from __future__ import annotations
from typing import Optional, Dict, Any
import polars as pl
from functools import lru_cache

from .io import load_listings, load_state_pps, load_city_pps, load_zip_pps

def listings_to_df(listings: list[dict]) -> pl.DataFrame:
    """
    Convert cleaned Listing dicts → Polars DataFrame.
    """
    return pl.DataFrame(listings)

def apply_filters(
    df: pl.DataFrame,
    states: list[str] | None,
    price_range: list[float] | None,
    min_beds: Optional[int],
) -> pl.DataFrame:
    out = df

    if states:
        out = out.filter(pl.col("state").is_in(states))

    if price_range:
        lo, hi = price_range
        out = out.filter((pl.col("price") >= lo) & (pl.col("price") < hi))

    if min_beds is not None:
        out = out.filter(pl.col("bed") >= min_beds)

    return out

def compute_kpis(dff: pl.DataFrame) -> Dict[str, Any]:
    if dff.is_empty():
        return {"median_price": 0.0, "median_size": 0.0, "count": 0, "trend_text": ""}

    med_price = dff.select(pl.col("price").median()).item()
    med_size = dff.select(pl.col("sqft").median()).item()
    count = dff.height
    return {"median_price": med_price, "median_size": med_size, "count": count, "trend_text": ""}

def compute_trend_df(dff: pl.DataFrame, bins: int = 10) -> pl.DataFrame:
    dff = dff.drop_nulls(["sqft", "price"])
    if dff.is_empty():
        return pl.DataFrame({"sqft": [], "price": []})

    min_s = float(dff.select(pl.col("sqft").min()).item())
    max_s = float(dff.select(pl.col("sqft").max()).item())
    step = max((max_s - min_s) / bins, 1.0)

    def bin_index(v):
        return int((v - min_s) // step)

    tmp = dff.with_columns(pl.col("sqft").map_elements(bin_index).alias("size_bin"))

    out = (
        tmp.group_by("size_bin")
           .agg(pl.col("price").mean().alias("price"))
           .with_columns(pl.col("size_bin").cast(float) * step + min_s + step / 2)
           .rename({tmp.columns[-1]: "sqft"})
           .select(["sqft", "price"])
    )
    return out

def _iqr(col: pl.Expr) -> pl.Expr:
    return (col.quantile(0.75, interpolation="nearest")
            - col.quantile(0.25, interpolation="nearest"))


def compute_baseline_stats(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Compute baseline feature medians/IQRs and load precomputed PPS values
    from the provided CSV files (city, state, zip).

    This replaces all median PPS computations previously done from df.
    """

    df = df.with_columns([
        (pl.col("bed") * pl.col("bath")).alias("bed_x_bath"),
        (pl.when(pl.col("bed") > 0)
           .then(pl.col("bath") / pl.col("bed"))
           .otherwise(None)
        ).alias("bath_per_bed"),
        (pl.when(pl.col("sqft") > 0)
           .then(pl.col("price") / pl.col("sqft"))
           .otherwise(None)
        ).alias("price_per_sqft"),
    ])

    features = [
        "bed", "bath", "sqft", "latitude", "longitude",
        "population", "lot_sqft", "bed_x_bath", "bath_per_bed"
    ]
    stats = {}

    for f in features:
        if f in df.columns:
            med = df.select(pl.col(f).median()).item()
            iqr = df.select(
                pl.col(f).quantile(0.75, interpolation="nearest")
                - pl.col(f).quantile(0.25, interpolation="nearest")
            ).item()

            stats[f] = {
                "median": float(med) if med is not None else 0.0,
                "iqr": float(iqr) if (iqr is not None and iqr > 0) else 1.0,
            }

    state_df = load_state_pps()
    city_df  = load_city_pps()
    zip_df   = load_zip_pps()

    pps_by_state = {
        str(row["state"]): float(row["price_per_sqft"])
        for row in state_df.iter_rows(named=True)
    }

    city_lookup = {}

    unique_city_state = (
        df.select(["city", "state"])
          .unique()
          .to_dict(as_series=False)
    )
    city_to_state = dict(zip(unique_city_state["city"], unique_city_state["state"]))

    # Populate city lookup
    for row in city_df.iter_rows(named=True):
        city = str(row["city"])
        pps  = float(row["price_per_sqft"])

        if city in city_to_state:
            state = city_to_state[city]
            key = f"{state}|{city}"
            city_lookup[key] = pps

    pps_by_city = city_lookup

    pps_by_zip = {
        str(row["zip"]).zfill(5): float(row["price_per_sqft"])
        for row in zip_df.iter_rows(named=True)
    }

    overall_pps = float(state_df["price_per_sqft"].median())

    return {
        "feature_stats": stats,
        "pps_overall": overall_pps,
        "pps_by_state": pps_by_state,
        "pps_by_city": pps_by_city,
        "pps_by_zip": pps_by_zip,
    }

def reference_pps(
    baseline: dict,
    state: str | None,
    city: str | None,
    zip: str | None = None,
) -> float:
    """
    Determine the reference PPS value using the priority:
    ZIP -> CITY -> STATE -> OVERALL.
    """

    # ZIP-LEVEL PRIORITY
    if zip:
        zip_str = str(zip).zfill(5)
        if zip_str in baseline.get("pps_by_zip", {}):
            return float(baseline["pps_by_zip"][zip_str])

    # CITY-LEVEL PRIORITY
    if state and city:
        key = f"{state}|{city}"
        if key in baseline.get("pps_by_city", {}):
            return float(baseline["pps_by_city"][key])

    # STATE-LEVEL PRIORITY
    if state in baseline.get("pps_by_state", {}):
        return float(baseline["pps_by_state"][state])

    # NATIONAL BASELINE
    return float(baseline.get("pps_overall", 200.0))



def robust_norm(value: float | None, stats: dict) -> float:
    if value is None:
        return 0.0
    med = float(stats.get("median", 0.0))
    iqr = float(stats.get("iqr", 1.0)) or 1.0
    return (float(value) - med) / iqr


@lru_cache(maxsize=1)
def load_baseline():
    listings = load_listings()
    df = listings_to_df(listings)
    df = df.filter((pl.col("price") > 0) & (pl.col("sqft") > 0))
    return compute_baseline_stats(df)