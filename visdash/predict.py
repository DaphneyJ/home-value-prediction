# visdash/predict.py
from __future__ import annotations
import json
import math

def load_model_results(path: str = "model_results.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _extract_weights(model_results: dict) -> dict:
    """Return feature -> mean_abs_shap weight map."""
    feats = model_results.get("feature_importance", [])
    return {f["feature"]: f.get("mean_abs_shap", 0.0) for f in feats}


def _baseline_price(model_results: dict) -> float:
    metrics = model_results.get("metrics", {})
    rmse = metrics.get("rmse", 0) or 0
    mae  = metrics.get("mae", 0) or 0
    return mae * 80 + rmse * 1.8


def estimate_price_value(
    bed: int,
    bath: int,
    sqft: int,
    latitude: float,
    longitude: float,
    population: int,
    lot_sqft: int,
    model_results: dict,
) -> float:

    weights = _extract_weights(model_results)

    bed_x_bath   = (bed or 0) * (bath or 0)
    bath_per_bed = (bath / bed) if bed else 0

    bed_scaled      = min((bed or 0) / 7, 1)
    bath_scaled     = min((bath or 0) / 7, 1)
    size_scaled     = min((sqft or 0) / 4500, 1)
    pop_scaled      = min((population or 0) / 1_000_000, 1)
    lot_scaled      = min((lot_sqft or 0) / 15000, 1)
    bxb_scaled      = min(bed_x_bath / 20, 1)
    bpb_scaled      = min(bath_per_bed / 2, 1)

    wsum = (
        weights.get("bed", 0)           * bed_scaled +
        weights.get("bath", 0)          * bath_scaled +
        weights.get("sqft", 0)          * size_scaled +
        weights.get("population", 0)    * pop_scaled +
        weights.get("lot_sqft", 0)      * lot_scaled +
        weights.get("bed_x_bath", 0)    * bxb_scaled +
        weights.get("bath_per_bed", 0)  * bpb_scaled +
        weights.get("latitude", 0)      * (latitude / 100) +
        weights.get("longitude", 0)     * (abs(longitude) / 200)
    )

    base_price = _baseline_price(model_results)
    est_price = base_price * (1 + wsum)

    # final smoothing & stability
    return max(est_price, 25000)  # never go negative or unrealistically low


def estimate_price_label(*args, **kwargs) -> str:
    value = estimate_price_value(*args, **kwargs)
    return f"Estimated Home Value: ${value:,.0f}"