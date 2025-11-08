# tests/test_predict.py

from visdash.predict import estimate_price_value

def _model():
    return {
        "metrics": {"rmse": 93678, "mae": 68089},
        "feature_importance": [
            {"feature": "bed",          "mean_abs_shap": 0.00124},
            {"feature": "bath",         "mean_abs_shap": 0.16765},
            {"feature": "sqft",         "mean_abs_shap": 0.07063},
            {"feature": "latitude",     "mean_abs_shap": 0.07073},
            {"feature": "longitude",    "mean_abs_shap": 0.05703},
            {"feature": "bed_x_bath",   "mean_abs_shap": 0.04139},
            {"feature": "population",   "mean_abs_shap": 0.00970},
            {"feature": "lot_sqft",     "mean_abs_shap": 0.00332},
            {"feature": "bath_per_bed", "mean_abs_shap": 0.03415},
        ],
        "model_summary": {
            "features_used": [
                "bed", "bath", "sqft", "latitude", "longitude",
                "bed_x_bath", "population", "lot_sqft", "bath_per_bed"
            ]
        }
    }


def _call(**kwargs):
    return estimate_price_value(
        kwargs.get("bed", 3),
        kwargs.get("bath", 2),
        kwargs.get("sqft", 1800),
        kwargs.get("latitude", 35.0),
        kwargs.get("longitude", -120.0),
        kwargs.get("population", 200000),
        kwargs.get("lot_sqft", 5000),
        _model()
    )


def test_bathrooms_have_larger_effect_than_bedrooms():
    v_beds = _call(bed=5) - _call(bed=2)
    
    v_baths = _call(bath=3) - _call(bath=1)
    assert v_baths > v_beds


def test_sqft_increase_raises_price():
    small = _call(sqft=1200)
    large = _call(sqft=2400)
    assert large > small


def test_bedrooms_still_increase_price_even_if_small_effect():
    low = _call(bed=2)
    high = _call(bed=4)
    assert high > low


def test_bath_per_bed_rewards_better_layout_efficiency():
    poor_layout = _call(bed=4, bath=1)
    
    good_layout = _call(bed=4, bath=3)
    assert good_layout > poor_layout


def test_bed_x_bath_synergy_is_reflected():
   
    baseline = _call(bed=3, bath=2)
    synergy = _call(bed=4, bath=3)
    assert synergy > baseline


def test_population_has_small_positive_effect():
    low_pop = _call(population=10_000)
    high_pop = _call(population=1_000_000)
    assert high_pop > low_pop
    assert (high_pop - low_pop) < (low_pop * 0.15)


def test_lot_sqft_has_very_small_effect():
    small_lot = _call(lot_sqft=3000)
    big_lot = _call(lot_sqft=15000)
    assert big_lot > small_lot

    sqft_effect = _call(sqft=2400) - _call(sqft=1200)
    lot_effect = big_lot - small_lot
    assert lot_effect < sqft_effect


def test_latitude_and_longitude_move_price_gradually():
    v1 = _call(latitude=30.0, longitude=-100.0)
    v2 = _call(latitude=45.0, longitude=-80.0)
    assert v2 != v1
    assert abs(v2 - v1) < (_call() * 0.5)


def test_price_has_floor_and_never_drops_too_low():
    val = _call(bed=0, bath=0, sqft=0, population=0, lot_sqft=0)
    assert val >= 25000