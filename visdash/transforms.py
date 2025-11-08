# visdash/transforms.py
from __future__ import annotations
from typing import Optional, Dict, Any
import polars as pl
from functools import lru_cache

from .io import load_listings


# -----------------------------
# Core dataframe helpers
# -----------------------------
def listings_to_df(listings: list[dict]) -> pl.DataFrame:
    """
    Convert cleaned Listing dicts → Polars DataFrame.
    """
    return pl.DataFrame(listings)


# -----------------------------
# Filtering
# -----------------------------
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


# -----------------------------
# KPIs
# -----------------------------
def compute_kpis(dff: pl.DataFrame) -> Dict[str, Any]:
    if dff.is_empty():
        return {"median_price": 0.0, "median_size": 0.0, "count": 0, "trend_text": ""}

    med_price = dff.select(pl.col("price").median()).item()
    med_size = dff.select(pl.col("sqft").median()).item()
    count = dff.height
    return {"median_price": med_price, "median_size": med_size, "count": count, "trend_text": ""}


# -----------------------------
# Trend Binning
# -----------------------------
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


# -----------------------------
# Baseline Computation
# -----------------------------
def _iqr(col: pl.Expr) -> pl.Expr:
    return (col.quantile(0.75, interpolation="nearest")
            - col.quantile(0.25, interpolation="nearest"))


def compute_baseline_stats(df: pl.DataFrame) -> Dict[str, Any]:
    """
    This is the *official* baseline used by predict.py.
    """
    df = df.with_columns([
        (pl.col("bed") * pl.col("bath")).alias("bed_x_bath"),
        (pl.when(pl.col("bed") > 0).then(pl.col("bath") / pl.col("bed")).otherwise(None)).alias("bath_per_bed"),
        (pl.when(pl.col("sqft") > 0).then(pl.col("price") / pl.col("sqft")).otherwise(None)).alias("price_per_sqft"),
    ])

    # Feature center & scale
    features = ["bed","bath","sqft","latitude","longitude","population","lot_sqft","bed_x_bath","bath_per_bed"]
    stats = {}
    for f in features:
        if f in df.columns:
            med = df.select(pl.col(f).median()).item()
            iqr = df.select(_iqr(pl.col(f))).item()
            stats[f] = {"median": float(med) if med is not None else 0.0,
                        "iqr": float(iqr) if (iqr is not None and iqr > 0) else 1.0}

    # price-per-sqft references
    overall_pps = float(df.select(pl.col("price_per_sqft").median()).item())

    pps_by_state = {
        r["state"]: float(r["pps"])
        for r in (
            df.drop_nulls(["state","price_per_sqft"])
              .group_by("state")
              .agg(pl.col("price_per_sqft").median().alias("pps"))
              .iter_rows(named=True)
        )
    }

    pps_by_city = {
        f"{r['state']}|{r['city']}": float(r["pps"])
        for r in (
            df.drop_nulls(["state","city","price_per_sqft"])
              .group_by(["state","city"])
              .agg(pl.col("price_per_sqft").median().alias("pps"))
              .iter_rows(named=True)
        )
    }

    return {
        "feature_stats": stats,
        "pps_overall": overall_pps,
        "pps_by_state": pps_by_state,
        "pps_by_city": pps_by_city,
    }


# -----------------------------
# Predictor Helpers
# -----------------------------
def reference_pps(baseline: dict, state: str | None, city: str | None) -> float:
    if state and city:
        key = f"{state}|{city}"
        if key in baseline.get("pps_by_city", {}):
            return float(baseline["pps_by_city"][key])
    if state and state in baseline.get("pps_by_state", {}):
        return float(baseline["pps_by_state"][state])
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