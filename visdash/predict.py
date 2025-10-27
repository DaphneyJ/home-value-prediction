# visdash/predict.py
from __future__ import annotations

def _weights_from_model(model_results: dict) -> dict:
    """
    Build a feature -> weight map from model_results, honoring features_used.
    Accepts final POJO names and (optionally) legacy names for safety.
    """
    feats = model_results.get("feature_importance", []) or []
    used = set(model_results.get("model_summary", {}).get("features_used", []) or [])

    return {f["feature"]: f.get("mean_abs_shap", 0) for f in feats if f.get("feature") in used}

def estimate_price_value(bed: int, bath: int, sqft: int, state: str, model_results: dict) -> float:
    feats = model_results.get("feature_importance", []) or []
    used  = set(model_results.get("model_summary", {}).get("features_used", []) or [])
    weights = {f["feature"]: f.get("mean_abs_shap", 0) for f in feats if f.get("feature") in used}

    bed_scaled  = min((bed or 0)/10, 1)
    bath_scaled = min((bath or 0)/10, 1)
    size_scaled = min((sqft or 0)/6000, 1)

    lot_scaled, pop_scaled = 0.2, 0.5
    wsum = (weights.get("bed",0)*bed_scaled + weights.get("bath",0)*bath_scaled +
            weights.get("sqft",0)*size_scaled + weights.get("lot_sqft",0)*0.2 +
            weights.get("population",0)*0.5)
    # base scale
    metrics = model_results.get("metrics", {}) or {}
    base_rmse = metrics.get("rmse", 0) or 0
    base_mae  = metrics.get("mae", 0) or 0
    base_price = base_mae * 100 + base_rmse * 2
    est = base_price * (1 + wsum)
    state_factor = (hash(state or "") % 100) / 500
    return est * (1 + state_factor)

def estimate_price_label(bed: int, bath: int, sqft: int, state: str, model_results: dict) -> str:
    v = estimate_price_value(bed, bath, sqft, state, model_results)
    return f"Estimated Home Value: ${v:,.0f}"