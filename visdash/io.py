# visdash/io.py
from __future__ import annotations
import csv, json, os, logging
from functools import lru_cache
from pathlib import Path
from typing import List
from .models import Listing, CleanedRecord, HousingRecord
from .keys import composite_key
from .config import CLEANED_PATH, HOUSING_PATH, MODEL_JSON_PATH
import polars as pl

# Module logger (for normal logs)
logger = logging.getLogger(__name__)

# Treat these as “missing”
_MISSING_TOKENS = {"", "nan", "na", "none", "null"}

_PARQUET_SUFFIX = ".fast.parquet"

def _cache_path_for(csv_path: str) -> Path:
    return Path(csv_path).with_suffix(_PARQUET_SUFFIX)


def load_cleaned_csv(path: str = CLEANED_PATH) -> list[CleanedRecord]:
    out: list[CleanedRecord] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            out.append(CleanedRecord.model_validate(raw))
    return out

def load_housing_csv(path: str = HOUSING_PATH) -> list[HousingRecord]:
    """
    Ultra-fast loader:
      • Uses Polars lazy scanning
      • Vectorized drop + filter
      • Auto Parquet caching with timestamp check
    """
    cache_path = _cache_path_for(path)
    csv_path = Path(path)

    # --- Fast path: reuse cache if still valid ---
    if cache_path.exists() and cache_path.stat().st_mtime > csv_path.stat().st_mtime:
        logger.info(f"Using cached Parquet {cache_path}")
        # Return raw dicts instead of validating every row
        records = pl.read_parquet(cache_path).to_dicts()
        for r in records[:100]:
            HousingRecord.model_validate(r)
        return records


    required = ["price", "bed", "bath", "acre_lot", "house_size", "city", "state", "zip_code"]
    lf = pl.scan_csv(
        path,
        null_values=list(_MISSING_TOKENS),
        ignore_errors=True,
        infer_schema_length=5000,
    )

    # Filter before collect
    lf = lf.filter(
        pl.all_horizontal([
            pl.col("price").is_not_null(),
            pl.col("bed").is_not_null(),
            pl.col("bath").is_not_null(),
            pl.col("acre_lot").is_not_null(),
            pl.col("house_size").is_not_null(),
            pl.col("city").is_not_null(),
            pl.col("state").is_not_null(),
            pl.col("zip_code").is_not_null(),
            (pl.col("price").cast(pl.Float64) > 0),
        ])
    )

    df = (
        lf.select([
            pl.col("price").cast(pl.Float64),
            pl.col("bed").cast(pl.Int64),
            pl.col("bath").cast(pl.Float64),
            pl.col("house_size").cast(pl.Float64),
            pl.col("acre_lot").cast(pl.Float64),
            pl.col("city").cast(pl.Utf8).fill_null("").str.strip_chars(),
            pl.col("state").cast(pl.Utf8).fill_null("").str.strip_chars(),
            pl.col("zip_code")
                .cast(pl.Utf8)
                .fill_null("")
                .str.strip_chars()
                .str.replace_all(r"[^0-9-]", "")
                .str.zfill(5),
            pl.col("status").cast(pl.Utf8).fill_null("for_sale").str.to_lowercase(),
            pl.col("brokered_by").cast(pl.Utf8).fill_null(""),
            pl.col("street").cast(pl.Utf8).fill_null(""),
            pl.col("prev_sold_date").cast(pl.Utf8).fill_null(""),
        ])
        .collect(streaming=True)
    )

    df = df.filter(pl.col("zip_code").str.len_chars() >= 5)

    logger.info(f"Loaded and validated {df.height:,} housing rows from {path}")
    df.write_parquet(cache_path)
    logger.info(f"Cached {df.height:,} rows to {cache_path}")

    return [HousingRecord.model_validate(r) for r in df.to_dicts()]



def merge_cleaned_housing(cleaned: list[CleanedRecord], housing: list[HousingRecord]) -> list[Listing]:
    """
    Join on (price, bed, bath, sqft, lot_sqft).
    For housing rows, convert house_size->sqft; acre_lot->lot_sqft (acres * 43_560).
    """
    cidx = {
        composite_key(c.price, c.bed, c.bath, c.sqft, c.lot_sqft): c
        for c in cleaned
    }
    results: list[Listing] = []
    for raw in housing:
        h = HousingRecord.model_validate(raw)
        sqft = h.house_size
        lot_sqft = float(h.acre_lot) * 43_560.0
        key = composite_key(h.price, h.bed, h.bath, sqft, lot_sqft)
        c = cidx.get(key)
        if not c:
            continue
        results.append(Listing(
            price=h.price, bed=h.bed, bath=h.bath,
            sqft=sqft, lot_sqft=lot_sqft, population=c.population,
            state=h.state, city=h.city, zip_code=h.zip_code, status=h.status,
            street=h.street, latitude=c.latitude, longitude=c.longitude,
            listed_date=None, brokered_by=h.brokered_by
        ))
    return results

@lru_cache(maxsize=4)
def load_model_results(path: str = MODEL_JSON_PATH) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)