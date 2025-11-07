# visdash/transforms.py
from __future__ import annotations
from typing import Optional, Dict, Any
import polars as pl
from .models import Listing


def listings_to_df(listings: list[Listing]) -> pl.DataFrame:
    """
    Convert Pydantic Listing objects → Polars DataFrame.
    """
    return pl.DataFrame([l.model_dump() for l in listings])


def apply_filters(
    df: pl.DataFrame,
    states: list[str] | None,
    price_range: list[float] | None,
    min_beds: Optional[int],
) -> pl.DataFrame:
    """
    Apply dashboard filters using Polars (fast).
    """
    out = df

    if states:
        out = out.filter(pl.col("state").is_in(states))

    if price_range:
        lo, hi = price_range
        out = out.filter((pl.col("price") >= lo) & (pl.col("price") <= hi))

    if min_beds is not None:
        out = out.filter(pl.col("bed") >= min_beds)

    return out


def compute_kpis(dff: pl.DataFrame) -> Dict[str, Any]:
    """
    Compute dashboard KPIs using Polars aggregation.
    """
    if dff.is_empty():
        return {"median_price": 0.0, "median_size": 0.0, "count": 0, "trend_text": ""}

    med_price = dff.select(pl.col("price").median()).item()
    med_size  = dff.select(pl.col("sqft").median()).item() if "sqft" in dff.columns else 0.0
    count     = dff.height

    # If multiple states, compare median pricing
    state_count = dff.select(pl.col("state").n_unique()).item()

    if state_count > 1:
        by_state = (
            dff.group_by("state")
               .agg(pl.col("price").median().alias("median_price"))
               .sort("median_price", descending=True)
        )
        top = by_state[0, "state"]
        bottom = by_state[-1, "state"]
        trend = f"{top} currently has the highest median price, while {bottom} appears most affordable."
    else:
        state = dff[0, "state"]
        trend = f"Showing data filtered to {state}."

    return {"median_price": med_price, "median_size": med_size, "count": count, "trend_text": trend}


def compute_trend_df(dff: pl.DataFrame, bins: int = 100) -> pl.DataFrame:
    dff = dff.drop_nulls(["sqft", "price"])
    if dff.is_empty():
        return pl.DataFrame({"sqft": [], "price": []})

    # Compute bin edges manually
    min_s = float(dff.select(pl.col("sqft").min()).item())
    max_s = float(dff.select(pl.col("sqft").max()).item())
    step = max((max_s - min_s) / bins, 1.0)
    edges = [min_s + i * step for i in range(bins + 1)]

    # Polars-compatible binning (no pl.cut)
    tmp = dff.with_columns([
        pl.col("sqft").map_elements(
            lambda v: next((i for i in range(len(edges)-1) if edges[i] <= v < edges[i+1]), None)
        ).alias("size_bin")
    ]).drop_nulls("size_bin")

    # Compute mean price per bin
    out = (
        tmp.group_by("size_bin")
           .agg(pl.col("price").mean().alias("price"))
           .with_columns([
               ((pl.col("size_bin").cast(float) * step) + min_s + (step/2)).alias("sqft")
           ])
           .select(["sqft", "price"])
    )

    return out
