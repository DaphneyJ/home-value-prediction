# tests/test_models.py
from visdash.models import Listing
import pytest

def test_listing_validates_minimal():
    obj = Listing(
        price=325000,
        bed=3,
        bath=2,                 # will coerce to float
        sqft=1650,              # cleaned name
        lot_sqft=8712,          # cleaned name; 0.2 acres ≈ 8712 sq ft
        population=24000,
        state="Florida",
        city="Tampa",
        zip_code="33602",
        status="for_sale",
    )
    assert obj.sqft == 1650
    assert obj.lot_sqft == 8712    

def test_listing_rejects_bad_zip():
    with pytest.raises(Exception):
        Listing(
            price=1, bed=1, bath=1, house_size=10, acre_lot=0.1, population=1,
            state="FL", city="X", zip_code="33", status="for_sale"
        )

# (Optional) nice-to-have: coercion from strings with commas/dollars
def test_listing_coerces_numeric_strings():
   obj = Listing(
       price="$325,000", bed="3", bath="2.0",
       sqft="1,650",              # cleaned schema
       lot_sqft="8,712",          # cleaned schema
       population="24000",
       state="FL", city="Miami", zip_code="33101", status="for_sale"
   )

   assert obj.price == 325000
   assert obj.sqft == 1650
   assert obj.lot_sqft == 8712.0    