import pytest
from visdash.predict import estimate_price_value, estimate_price_label
from visdash.transforms import load_baseline, reference_pps

HIGH_VOLATILITY_STATES = {"California", "New York", "Hawaii"}
MEDIUM_VOLATILITY_STATES = {"Florida", "Georgia", "Texas", "Arizona", "Colorado", "North Carolina"}


def bounded_expected(price, sqft, state, city, zip=None):
    baseline = load_baseline()
    pps = reference_pps(baseline, state, city, zip)
    expected = sqft * pps

    if state in HIGH_VOLATILITY_STATES:
        low, high = expected * 0.50, expected * 1.50
    elif state in MEDIUM_VOLATILITY_STATES:
        low, high = expected * 0.65, expected * 1.35
    else:
        low, high = expected * 0.75, expected * 1.25

    assert low < price < high, (
        f"\nPrice {price:,.0f} outside range [{low:,.0f}, {high:,.0f}] "
        f"for state={state}, city={city}, zip={zip}, expected baseline={expected:,.0f}"
    )


def predict(**kwargs):
    from visdash.io import load_model_results
    model_results = load_model_results()
    return estimate_price_value(model_results=model_results, **kwargs)


def test_miami_3_2():
    price = predict(
        bed=3, bath=2, sqft=1800, lot_sqft=5500, population=450000,
        latitude=25.8, longitude=-80.2,
        state="Florida", city="Miami", zip="33101"
    )
    bounded_expected(price, 1800, "Florida", "Miami", "33101")


def test_orlando_4_3():
    price = predict(
        bed=4, bath=3, sqft=2400, lot_sqft=7000, population=310000,
        latitude=28.5, longitude=-81.4,
        state="Florida", city="Orlando", zip="32801"
    )
    bounded_expected(price, 2400, "Florida", "Orlando", "32801")


def test_atlanta_3_2():
    price = predict(
        bed=3, bath=2, sqft=1600, lot_sqft=5000, population=498000,
        latitude=33.7, longitude=-84.4,
        state="Georgia", city="Atlanta", zip="30301"
    )
    bounded_expected(price, 1600, "Georgia", "Atlanta", "30301")


def test_silicon_valley_starter():
    price = predict(
        bed=3, bath=2, sqft=1350, lot_sqft=6000, population=90000,
        latitude=37.3, longitude=-122.0,
        state="California", city="Sunnyvale", zip="94086"
    )
    bounded_expected(price, 1350, "California", "Sunnyvale", "94086")


def test_los_angeles_large_home():
    price = predict(
        bed=5, bath=4, sqft=3200, lot_sqft=8200, population=4000000,
        latitude=34.1, longitude=-118.3,
        state="California", city="Los Angeles", zip="90001"
    )
    bounded_expected(price, 3200, "California", "Los Angeles", "90001")


def test_denver_townhome():
    price = predict(
        bed=3, bath=3, sqft=1900, lot_sqft=0, population=720000,
        latitude=39.7, longitude=-104.9,
        state="Colorado", city="Denver", zip="80202"
    )
    bounded_expected(price, 1900, "Colorado", "Denver", "80202")


def test_chicago_bungalow():
    price = predict(
        bed=3, bath=1, sqft=1500, lot_sqft=4000, population=2700000,
        latitude=41.9, longitude=-87.6,
        state="Illinois", city="Chicago", zip="60601"
    )
    bounded_expected(price, 1500, "Illinois", "Chicago", "60601")


def test_honolulu_small_home():
    price = predict(
        bed=2, bath=1, sqft=1000, lot_sqft=4000, population=345000,
        latitude=21.3, longitude=-157.8,
        state="Hawaii", city="Honolulu", zip="96801"
    )
    bounded_expected(price, 1000, "Hawaii", "Honolulu", "96801")


def test_dallas_family_home():
    price = predict(
        bed=4, bath=3, sqft=2600, lot_sqft=7500, population=1300000,
        latitude=32.8, longitude=-96.8,
        state="Texas", city="Dallas", zip="75201"
    )
    bounded_expected(price, 2600, "Texas", "Dallas", "75201")


def test_label_formatting():
    label = estimate_price_label(
        bed=3, bath=2, sqft=1600, lot_sqft=5000, population=100000,
        latitude=35, longitude=-90,
        state="Georgia", city="Atlanta", zip="30301",
        model_results=__import__("visdash.io").io.load_model_results()
    )
    assert label.startswith("$")