from decimal import Decimal, ROUND_HALF_UP

def _q(val, places: int) -> float:
    return float(Decimal(str(val)).quantize(Decimal("1." + "0"*places), rounding=ROUND_HALF_UP))

def composite_key(price: int, bed: int, bath: float, sqft: int, lot_sqft: float) -> tuple:
    return (int(price), int(bed), _q(bath, 3), int(sqft), _q(lot_sqft, 1))