import pytest
from visdash.models import Listing


def test_listing_validates_minimal():
    obj = Listing(
        price=325000,
        bed=3,
        bath=2,
        sqft=1650,
        population=24000,
        lot_sqft=8712,
        city="Tampa",
        state="Florida",
    )

    assert obj.price == 325000
    assert obj.bed == 3
    assert obj.bath == 2.0
    assert obj.sqft == 1650
    assert obj.lot_sqft == 8712
    assert obj.city == "Tampa"
    assert obj.state == "Florida"
    assert obj.zip is None


def test_listing_accepts_zip_string_and_preserves_leading_zero():
    obj = Listing(
        price=400000,
        bed=4,
        bath=2.5,
        sqft=2200,
        population=55000,
        lot_sqft=7400,
        city="Boston",
        state="MA",
        zip="02134",
    )

    assert obj.zip == "02134"
    assert isinstance(obj.zip, str)


def test_listing_accepts_numeric_zip_and_casts_to_string():
    obj = Listing(
        price=500000,
        bed=3,
        bath=2,
        sqft=1800,
        population=150000,
        lot_sqft=6000,
        city="Denver",
        state="CO",
        zip=80210,
    )

    assert obj.zip == "80210"
    assert isinstance(obj.zip, str)


def test_listing_rejects_missing_required():
    """All required numeric fields must be present."""
    with pytest.raises(Exception):
        Listing(
            price=100000,
            bed=2,
            bath=1,
            population=5000,
            lot_sqft=3000,
            city="Orlando",
            state="FL",
        )


def test_listing_coerces_numeric_strings():
    obj = Listing(
        price="$325,000",
        bed="3",
        bath="2.0",
        sqft="1,650",
        lot_sqft="8,712",
        population="24000",
        city="Miami",
        state="FL",
    )

    assert obj.price == 325000
    assert obj.bed == 3
    assert obj.bath == 2.0
    assert obj.sqft == 1650
    assert obj.lot_sqft == 8712.0
    assert obj.population == 24000


def test_listing_allows_zip_being_none():
    obj = Listing(
        price=250000,
        bed=2,
        bath=1,
        sqft=900,
        population=8000,
        lot_sqft=3000,
        city="Key West",
        state="FL",
        zip=None,
    )
    assert obj.zip is None