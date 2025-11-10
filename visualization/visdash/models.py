# visdash/models.py
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict

def _num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("$", "").replace(",", "")
    return float(s) if s else None

def _coerce_price(v):
    n = _num(v)
    if n is None:
        raise ValueError("price missing")
    return int(round(n))

def _coerce_int(v):
    n = _num(v)
    return int(round(n)) if n is not None else None

def _coerce_float(v):
    n = _num(v)
    return float(n) if n is not None else None

class Listing(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    price: int = Field(..., gt=0)
    bed: int = Field(..., ge=0)
    bath: float = Field(..., ge=0)
    sqft: int = Field(..., gt=0)

    latitude: Optional[float] = None
    longitude: Optional[float] = None

    city: str
    state: str
    
    zip: Optional[str] = Field(default=None, alias="zip")

    bed_x_bath: Optional[int] = None
    population: int = Field(..., ge=0)
    lot_sqft: float = Field(..., ge=0)
    bath_per_bed: Optional[float] = None

    @field_validator("price", mode="before")
    @classmethod
    def _v_price(cls, v): return _coerce_price(v)

    @field_validator("bed", "sqft", "population", "bed_x_bath", mode="before")
    @classmethod
    def _v_ints(cls, v): return _coerce_int(v)

    @field_validator("bath", "latitude", "longitude", "lot_sqft", "bath_per_bed", mode="before")
    @classmethod
    def _v_floats(cls, v): return _coerce_float(v)
    
    @field_validator("zip", mode="before")
    @classmethod
    def _v_zip(cls, v):
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        s = s.split(".")[0]
        return s.zfill(5)
