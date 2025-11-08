# visdash/predict.py
from __future__ import annotations
from typing import Dict, Any

def _weights_from_results(model_results: Dict[str, Any]) -> Dict[str, float]:
    used = set((model_results.get("model_summary") or {}).get("features_used", []) or [])
    feats = model_results.get("feature_importance") or []
    return {f["feature"]: float(f.get("mean_abs_shap", 0.0))
            for f in feats if f.get("feature") in used}


def _confidence_scale(model_results: Dict[str, Any]) -> float:
    m = model_results.get("metrics", {}) or {}
    r2   = float(m.get("r2", 0.0) or 0.0)
    rmse = float(m.get("rmse", 0.0) or 0.0)
    mae  = float(m.get("mae",  0.0) or 0.0)
    err_ratio = (mae / rmse) if rmse > 0 else 1.0
    scale = 0.55 + 0.35 * r2 + 0.10 * err_ratio
    return max(0.60, min(scale, 1.00))


def estimate_price_value(
    *,
    bed: float,
    bath: float,
    sqft: float,
    latitude: float,
    longitude: float,
    population: float,
    lot_sqft: float,
    state: str | None,
    city: str | None,
    baseline: Dict[str, Any],
    model_results: Dict[str, Any],
) -> float:
    from .transforms import robust_norm, reference_pps

    # 1) PPS Anchor (pure data-driven)
    pps = reference_pps(baseline, state, city)
    base_price = float(sqft or 0.0) * float(pps)

    # 2) Normalized feature signals
    stats = baseline.get("feature_stats", {})
    bed_x_bath   = (bed or 0.0) * (bath or 0.0)
    bath_per_bed = (bath / bed) if (bed and bed != 0) else 0.0

    signals = {
        "bed":           robust_norm(bed,          stats.get("bed", {})),
        "bath":          robust_norm(bath,         stats.get("bath", {})),
        "sqft":          robust_norm(sqft,         stats.get("sqft", {})),
        "latitude":      robust_norm(latitude,     stats.get("latitude", {})),
        "longitude":     robust_norm(longitude,    stats.get("longitude", {})),
        "population":    robust_norm(population,   stats.get("population", {})),
        "lot_sqft":      robust_norm(lot_sqft,     stats.get("lot_sqft", {})),
        "bed_x_bath":    robust_norm(bed_x_bath,   stats.get("bed_x_bath", {})),
        "bath_per_bed":  robust_norm(bath_per_bed, stats.get("bath_per_bed", {})),
    }

    W = _weights_from_results(model_results)
    usable = {k: W[k] for k in W if k in signals}
    if not usable:
        return max(base_price, 10000.0)

    total = sum(usable.values())
    normW = {k: usable[k] / total for k in usable} if total > 0 else {k: 0.0}

    conf = _confidence_scale(model_results)
    blend = sum(normW[k] * signals[k] for k in normW.keys())

    # Adjustment limited to ±15%
    adj = conf * blend * 0.15
    adj = max(min(adj, 0.15), -0.15)

    price = base_price * (1.0 + adj)

    # 3) SHAP Guided State/City Market Uplift (the missing fix)
    state_phi = float(W.get("state", 0.0))
    city_phi  = float(W.get("city", 0.0))

    if state:
        price *= (1.0 + state_phi * 0.10)
    if city:
        price *= (1.0 + city_phi * 0.06)

    return max(float(price), 10000.0)


def estimate_price_label(**kwargs):
    value = estimate_price_value(**kwargs)
    return f"${value:,.0f}"