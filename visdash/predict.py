# visdash/predict.py
from __future__ import annotations
from typing import Dict, Any
from .transforms import load_baseline, robust_norm, reference_pps


def _weights_from_results(model_results: Dict[str, Any]) -> Dict[str, float]:
    feats = model_results.get("feature_importance", []) or []
    used = set((model_results.get("model_summary") or {}).get("features_used", []))
    return {
        f["feature"]: float(f.get("mean_abs_shap", 0.0))
        for f in feats
        if f.get("feature") in used
    }


def _confidence_scale(model_results: Dict[str, Any]) -> float:
    m = model_results.get("metrics", {}) or {}
    r2 = float(m.get("r2", 0.0))
    rmse = float(m.get("rmse", 0.0) or 1.0)
    mae = float(m.get("mae", 0.0) or 1.0)
    err_ratio = mae / rmse  # ~0–1
    # Output 0.55–0.90 → how aggressively we trust SHAP signals
    return max(0.55, min(0.90, 0.40 + 0.35 * r2 + 0.15 * err_ratio))


def estimate_price_value(
    *,
    bed: float,
    bath: float,
    sqft: float,
    lot_sqft: float,
    population: float,
    latitude: float,
    longitude: float,
    state: str | None,
    city: str | None,
    model_results: Dict[str, Any],
) -> float:
    baseline = load_baseline()
    feature_stats = baseline.get("feature_stats", {})

    # -----------------------------
    # 1) Base price using market PPS
    # -----------------------------
    pps = reference_pps(baseline, state, city)
    base_price = max(float(sqft), 0.0) * float(pps)

    # -----------------------------
    # 2) Build normalized signals
    # -----------------------------
    bed_x_bath = (bed or 0.0) * (bath or 0.0)
    bath_per_bed = (bath / bed) if (bed and bed > 0) else 0.0

    signals = {
        "bed":          robust_norm(bed,          feature_stats.get("bed", {})),
        "bath":         robust_norm(bath,         feature_stats.get("bath", {})),
        "sqft":         robust_norm(sqft,         feature_stats.get("sqft", {})),
        "population":   robust_norm(population,   feature_stats.get("population", {})),
        "lot_sqft":     robust_norm(lot_sqft,     feature_stats.get("lot_sqft", {})),
        "latitude":     robust_norm(latitude,     feature_stats.get("latitude", {})),
        "longitude":    robust_norm(longitude,    feature_stats.get("longitude", {})),
        "bed_x_bath":   robust_norm(bed_x_bath,   feature_stats.get("bed_x_bath", {})),
        "bath_per_bed": robust_norm(bath_per_bed, feature_stats.get("bath_per_bed", {})),
    }

    # -----------------------------
    # 3) SHAP-weighted normalized blend
    # -----------------------------
    W = _weights_from_results(model_results)
    W = {k: v for k, v in W.items() if k in signals}

    if W:
        total_w = sum(W.values()) or 1.0
        normW = {k: (v / total_w) for k, v in W.items()}
        conf = _confidence_scale(model_results)
        blend = sum(normW[k] * signals[k] for k in normW)
        price = base_price * (1.0 + conf * blend * 0.10)  # <--- small, safe influence
    else:
        price = base_price

    # -----------------------------
    # 4) Mild categorical uplift for state & city
    # -----------------------------
    state_phi = float(W.get("state", 0.0))
    city_phi  = float(W.get("city", 0.0))

    price *= (1.0 + state_phi * 0.08)  # ~4–7% effect for expensive states
    price *= (1.0 + city_phi * 0.03)   # ~0.5–2% neighborhood effect

    return max(float(price), 10000.0)


def estimate_price_label(**kwargs):
    value = estimate_price_value(**kwargs)
    return f"${value:,.0f}"