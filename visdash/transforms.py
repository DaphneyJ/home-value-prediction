# visdash/transforms.py
from __future__ import annotations
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from .models import Listing

def listings_to_df(listings: list[Listing]) -> pd.DataFrame:
    # Single DF materialization point (for plotting)
    return pd.DataFrame([l.model_dump() for l in listings])

def apply_filters(
    df: pd.DataFrame,
    states: list[str] | None,
    price_range: list[float] | None,
    min_beds: Optional[int],
) -> pd.DataFrame:
    out = df
    if states:
        out = out[out["state"].isin(states)]
    if price_range:
        lo, hi = price_range
        out = out[(out["price"] >= lo) & (out["price"] <= hi)]
    if min_beds is not None:
        out = out[out["bed"] >= min_beds]
    return out

def compute_kpis(dff: pd.DataFrame) -> Dict[str, Any]:
    if dff.empty:
        return {"median_price": 0.0, "median_size": 0.0, "count": 0, "trend_text": ""}

    med_price = float(dff["price"].median())
    med_size  = float(dff["sqft"].median()) if "sqft" in dff.columns else 0.0
    count     = int(len(dff))

    if dff["state"].nunique() > 1:
        by_state = (
            dff.groupby("state", observed=False)["price"]
               .median()
               .sort_values(ascending=False)
        )
        trend = (
            f"{by_state.index[0]} currently has the highest median price, "
            f"while {by_state.index[-1]} appears most affordable."
        )
    else:
        trend = f"Showing data filtered to {dff['state'].iloc[0]}."

    return {"median_price": med_price, "median_size": med_size, "count": count, "trend_text": trend}

def compute_trend_df(dff: pd.DataFrame, bins: int = 100) -> pd.DataFrame:
    tmp = dff.dropna(subset=["sqft", "price"]).copy()
    if tmp.empty:
        return pd.DataFrame({"sqft": [], "price": []})
    tmp["size_bin"] = pd.cut(tmp["sqft"], bins=bins)
    trend = tmp.groupby("size_bin", observed=False)["price"].mean().reset_index()
    trend["sqft"] = trend["size_bin"].apply(lambda x: x.mid if pd.notnull(x) else np.nan)
    return trend[["sqft", "price"]]