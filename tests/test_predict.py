import pytest
from visdash.predict import estimate_price_value, estimate_price_label


# -------------------------------------------------------------------------
# Test Baseline (Stable + Matches transforms.compute_baseline_stats shape)
# -------------------------------------------------------------------------
TEST_BASELINE = {
    "feature_stats": {
        "bed":           {"median": 3,  "iqr": 1},
        "bath":          {"median": 2,  "iqr": 1},
        "sqft":          {"median": 1900, "iqr": 800},
        "latitude":      {"median": 37,  "iqr": 8},
        "longitude":     {"median": -95, "iqr": 10},
        "population":    {"median": 200000, "iqr": 150000},
        "lot_sqft":      {"median": 6500, "iqr": 3500},
        "bed_x_bath":    {"median": 6, "iqr": 3},
        "bath_per_bed":  {"median": 0.67, "iqr": 0.33},
    },

    # median PPS references
    "pps_overall": 200,
    "pps_by_state": {
        "Florida":     190,
        "Georgia":     165,
        "California":  420,
        "Texas":       150,
        "New York":    390,
        "Illinois":    160,
        "Colorado":    310,
        "Arizona":     210,
        "Michigan":    150,
        "Minnesota":   165,
        "Hawaii":      620,
    },
    "pps_by_city": {
        "California|Sunnyvale": 900,
        "California|Los Angeles": 650,
        "California|Santa Monica": 1200,
        "New York|Manhattan": 1400,
        "Colorado|Boulder": 480,
        "Hawaii|Honolulu": 1100,
    }
}


# -------------------------------------------------------------------------
# SHAP + metrics fixture (same importance ordering as your model summary)
# -------------------------------------------------------------------------
TEST_MODEL_RESULTS = {
    "feature_importance": [
        {"feature": "bed", "mean_abs_shap": 0.00124},
        {"feature": "bath", "mean_abs_shap": 0.16765},
        {"feature": "sqft", "mean_abs_shap": 0.07063},
        {"feature": "latitude", "mean_abs_shap": 0.07073},
        {"feature": "longitude", "mean_abs_shap": 0.05703},
        {"feature": "city", "mean_abs_shap": 0.04965},
        {"feature": "state", "mean_abs_shap": 0.49450},
        {"feature": "bed_x_bath", "mean_abs_shap": 0.04139},
        {"feature": "population", "mean_abs_shap": 0.00970},
        {"feature": "lot_sqft", "mean_abs_shap": 0.00332},
        {"feature": "bath_per_bed", "mean_abs_shap": 0.03415},
    ],
    "model_summary": {
        "features_used": [
            "bed","bath","sqft","latitude","longitude","city","state",
            "bed_x_bath","population","lot_sqft","bath_per_bed"
        ]
    },
    "metrics": {"rmse": 93678.12, "mae": 68089.06}
}


def predict(**kwargs):
    return estimate_price_value(baseline=TEST_BASELINE, model_results=TEST_MODEL_RESULTS, **kwargs)


# -------------------------------------------------------------------------
# Core Metro Homes (previous tests retained + validated)
# -------------------------------------------------------------------------
def test_miami_3_2():
    price = predict(bed=3, bath=2, sqft=1800, lot_sqft=5500, population=450000,
                    latitude=25.8, longitude=-80.2, state="Florida", city="Miami")
    assert 350000 < price < 600000


def test_orlando_4_3():
    price = predict(bed=4, bath=3, sqft=2400, lot_sqft=7000, population=310000,
                    latitude=28.5, longitude=-81.4, state="Florida", city="Orlando")
    assert 380000 < price < 650000


def test_atlanta_3_2():
    price = predict(bed=3, bath=2, sqft=1600, lot_sqft=5000, population=498000,
                    latitude=33.7, longitude=-84.4, state="Georgia", city="Atlanta")
    assert 260000 < price < 450000


# -------------------------------------------------------------------------
# Silicon Valley, LA, Denver, Chicago
# -------------------------------------------------------------------------
def test_silicon_valley_starter():
    price = predict(bed=3, bath=2, sqft=1350, lot_sqft=6000, population=90000,
                    latitude=37.3, longitude=-122.0, state="California", city="Sunnyvale")
    assert 900000 < price < 1600000


def test_la_large_home():
    price = predict(bed=5, bath=4, sqft=3200, lot_sqft=8200, population=4000000,
                    latitude=34.1, longitude=-118.3, state="California", city="Los Angeles")
    assert 1200000 < price < 2800000


def test_denver_townhome():
    price = predict(bed=3, bath=3, sqft=1900, lot_sqft=0, population=720000,
                    latitude=39.7, longitude=-104.9, state="Colorado", city="Denver")
    assert 420000 < price < 780000


def test_chicago_bungalow():
    price = predict(bed=3, bath=1, sqft=1500, lot_sqft=4000, population=2700000,
                    latitude=41.9, longitude=-87.6, state="Illinois", city="Chicago")
    assert 240000 < price < 430000


# -------------------------------------------------------------------------
# New High-End + Rural + Edge Markets (added for comprehensive coverage)
# -------------------------------------------------------------------------
def test_beverly_hills_luxury():
    price = predict(bed=5, bath=6, sqft=4200, lot_sqft=12000, population=35000,
                    latitude=34.07, longitude=-118.4, state="California", city="Los Angeles")
    assert price > 3000000


def test_manhattan_condo():
    price = predict(bed=2, bath=2, sqft=1200, lot_sqft=0, population=1600000,
                    latitude=40.78, longitude=-73.96, state="New York", city="Manhattan")
    assert 1200000 < price < 3000000


def test_boulder_college_town():
    price = predict(bed=3, bath=2, sqft=1800, lot_sqft=5000, population=108000,
                    latitude=40.0, longitude=-105.3, state="Colorado", city="Boulder")
    assert 650000 < price < 1200000


def test_honolulu_small_home():
    price = predict(bed=2, bath=1, sqft=1000, lot_sqft=4000, population=345000,
                    latitude=21.3, longitude=-157.8, state="Hawaii", city="Honolulu")
    assert 600000 < price < 1200000


def test_minneapolis_midwest_cold_market():
    price = predict(bed=3, bath=2, sqft=1700, lot_sqft=6500, population=425000,
                    latitude=44.9, longitude=-93.3, state="Minnesota", city="Minneapolis")
    assert 250000 < price < 450000


def test_rural_kansas_small_home():
    price = predict(bed=2, bath=1, sqft=950, lot_sqft=8000, population=15000,
                    latitude=38.9, longitude=-97.2, state="Kansas", city="Junction City")
    assert 90000 < price < 190000


# -------------------------------------------------------------------------
# Label formatting smoke test
# -------------------------------------------------------------------------
def test_label_formatting():
    label = estimate_price_label(
        bed=3, bath=2, sqft=1600, lot_sqft=5000, population=100000,
        latitude=35, longitude=-90, state="Georgia", city="Atlanta",
        baseline=TEST_BASELINE, model_results=TEST_MODEL_RESULTS
    )
    assert label.startswith("$") and "," in label