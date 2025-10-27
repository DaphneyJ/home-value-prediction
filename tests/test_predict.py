# tests/test_predict.py
from visdash.predict import estimate_price_value

def test_estimator_increases_with_beds():
    model_results = {
        "metrics":{"rmse":1000,"mae":500},
        "feature_importance":[
            {"feature":"bed","mean_abs_shap":0.8},
            {"feature":"bath","mean_abs_shap":0.1},
            {"feature":"house_size","mean_abs_shap":0.1},
        ],
        "model_summary":{"features_used":["bed","bath","house_size"]},
    }
    v2 = estimate_price_value(2,2,1500,"FL", model_results)  # (bed, bath, house_size, state, results)
    v5 = estimate_price_value(5,2,1500,"FL", model_results)
    assert v5 > v2

def test_estimator_increases_with_house_size():
    model_results = {
        "metrics": {"rmse": 1000, "mae": 500},
        "feature_importance": [
            {"feature": "bed",  "mean_abs_shap": 0.1},
            {"feature": "bath", "mean_abs_shap": 0.1},
            {"feature": "sqft", "mean_abs_shap": 0.8},
        ],
        "model_summary": {"features_used": ["bed", "bath", "sqft"]},
    }
    small = estimate_price_value(3, 2, 1200, "FL", model_results)
    large = estimate_price_value(3, 2, 2400, "FL", model_results)
    assert large > small
