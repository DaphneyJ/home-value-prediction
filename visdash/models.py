# visdash/models.py
from __future__ import annotations
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator, ConfigDict
import datetime as dt
import re

ZIP_RE = re.compile(r"^\d{5}(-\d{4})?$")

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

def _coerce_date(v):
    if not v:
        return None
    return dt.date.fromisoformat(str(v))

def _validate_zip(v: str):
    if not ZIP_RE.match(v):
        raise ValueError("zip_code must be NNNNN or NNNNN-NNNN")
    return v

# ---------------------------------------------------------------------
# FINAL merged listing used by the app (no normalization)
# ---------------------------------------------------------------------
class Listing(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    price: int = Field(..., gt=0)
    bed: int = Field(..., ge=0)
    bath: float = Field(..., ge=0)
    sqft: int = Field(..., gt=0)
    lot_sqft: float = Field(..., ge=0)
    population: int = Field(..., ge=0)

    state: str
    city: str
    zip_code: str
    status: Literal["for_sale", "pending", "sold"] = "for_sale"

    street: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    listed_date: Optional[dt.date] = None
    brokered_by: Optional[str] = None

    @field_validator("price", mode="before")
    @classmethod
    def _v_price(cls, v): return _coerce_price(v)

    @field_validator("bed", "sqft", "population", mode="before")
    @classmethod
    def _v_ints(cls, v): return _coerce_int(v)

    @field_validator("bath", "lot_sqft", "latitude", "longitude", mode="before")
    @classmethod
    def _v_floats(cls, v): return _coerce_float(v)

    @field_validator("zip_code")
    @classmethod
    def _v_zip(cls, v): return _validate_zip(v)

    @field_validator("listed_date", mode="before")
    @classmethod
    def _v_date(cls, v): return _coerce_date(v)

# ---------------------------------------------------------------------
# Cleaned CSV row: EXACT disk schema
# price,bed,bath,sqft,latitude,longitude,bed_x_bath,population,lot_sqft
# ---------------------------------------------------------------------
class CleanedRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    price: int
    bed: int
    bath: float
    sqft: int
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    bed_x_bath: Optional[int] = None
    population: int
    lot_sqft: float

    @field_validator("price", mode="before")
    @classmethod
    def _v_price(cls, v): return _coerce_price(v)

    @field_validator("bed", "sqft", "population", "bed_x_bath", mode="before")
    @classmethod
    def _v_ints(cls, v): return _coerce_int(v)

    @field_validator("bath", "latitude", "longitude", "lot_sqft", mode="before")
    @classmethod
    def _v_floats(cls, v): return _coerce_float(v)

# ---------------------------------------------------------------------
# Housing CSV row: EXACT disk schema
# brokered_by,status,price,bed,bath,acre_lot,street,city,state,zip_code,house_size,prev_sold_date
# ---------------------------------------------------------------------
class HousingRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    # Come back to this
    # brokered_by: Optional[str] = None
    # status: Literal["for_sale", "pending", "sold"] = "for_sale"
    # price: int
    # bed: int
    # bath: float
    # acre_lot: float
    # street: Optional[str] = None
    # city: str
    # state: str
    # zip_code: str
    # house_size: int
    # prev_sold_date: Optional[dt.date] = None
    brokered_by: Optional[str] = None
    status: Optional[str] = None
    price: Optional[float] = None
    bed: Optional[float] = None
    bath: Optional[float] = None
    acre_lot: Optional[float] = None
    street: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    house_size: Optional[float] = None
    prev_sold_date: Optional[str] = None

    # MAKE SURE TO COME BACK TO THIS IN FINAL IMPLEMENTATION
    # @field_validator("price", mode="before")
    # @classmethod
    # def _v_price(cls, v): return _coerce_price(v)

    # @field_validator("bed", "house_size", mode="before")
    # @classmethod
    # def _v_ints(cls, v): return _coerce_int(v)

    # @field_validator("bath", "acre_lot", mode="before")
    # @classmethod
    # def _v_floats(cls, v): return _coerce_float(v)

    # @field_validator("zip_code")
    # @classmethod
    # def _v_zip(cls, v): return _validate_zip(v)

    # @field_validator("prev_sold_date", mode="before")
    # @classmethod
    # def _v_date(cls, v): return _coerce_date(v)