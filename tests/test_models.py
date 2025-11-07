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


def test_listing_rejects_missing_required():
    """All required numeric fields must be present."""
    with pytest.raises(Exception):
        Listing(
            price=100000,
            bed=2,
            bath=1,
            # sqft missing → should fail
            population=5000,
            lot_sqft=3000,
            city="Orlando",
            state="FL"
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