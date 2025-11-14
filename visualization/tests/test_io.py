# visdash/io.py
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List

import polars as pl

from visdash.config import CLEANED_PATH, MODEL_JSON_PATH
from visdash.models import Listing
from visdash.io import load_state_pps, load_city_pps, load_zip_pps

logger = logging.getLogger(__name__)

_PARQUET_SUFFIX = ".fast.parquet"
_MISSING_TOKENS = ["", "null", "nan", "na", "none"]


def _cache_path_for(csv_path: str | Path) -> Path:
    """Return the parquet cache path for a given CSV path."""
    return Path(csv_path).with_suffix(_PARQUET_SUFFIX)


@lru_cache(maxsize=2)
def load_listings(path: str = CLEANED_PATH) -> List[Listing]:
    """
    Load the cleaned listings as validated Pydantic Listing objects.
    Uses Polars for I/O and a parquet cache for fast reloads.

    Notes for tests:
      - The first call (per unique `path`) creates the parquet cache if missing.
      - Because of @lru_cache, if a test deletes the parquet file and calls this
        function again with the same `path`, it should also call
        `load_listings.cache_clear()` to force re-execution and cache re-creation.
    """
    path = Path(path)
    cache_path = _cache_path_for(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        logger.info(f"Loading listings from cached parquet: {cache_path}")
        df = pl.read_parquet(cache_path)
        
        if "zip" in df.columns:
            df = df.with_columns(pl.col("zip").cast(pl.Utf8))
    else:
        logger.info(f"Loading listings CSV via Polars: {path}")
        df = pl.read_csv(
            path,
            null_values=_MISSING_TOKENS,
            infer_schema_length=5000,
        )
        
        if "zip" in df.columns:
            df = df.with_columns(pl.col("zip").cast(pl.Utf8))

        logger.info(f"Creating parquet cache: {cache_path}")
        df.write_parquet(str(cache_path))

    records: List[Listing] = []
    for row in df.to_dicts():
        try:
            records.append(Listing.model_validate(row))
        except Exception:
            continue

    logger.info(f"Loaded {len(records):,} valid listings from {path}")
    return records


@lru_cache(maxsize=4)
def load_model_results(path: str = MODEL_JSON_PATH) -> dict:
    """
    Load stored ML model output (JSON). Returns {} if missing.
    """
    p = Path(path)
    if not p.exists():
        logger.warning(f"Model results not found at: {p}")
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)
    
def test_load_state_pps():
    df = load_state_pps()
    assert isinstance(df, pl.DataFrame)
    assert "price_per_sqft" in df.columns
    load_state_pps.cache_clear()

def test_load_city_pps():
    df = load_city_pps()
    assert isinstance(df, pl.DataFrame)
    assert "price_per_sqft" in df.columns
    load_city_pps.cache_clear()

def test_load_zip_pps():
    df = load_zip_pps()
    assert isinstance(df, pl.DataFrame)
    assert "price_per_sqft" in df.columns
    load_zip_pps.cache_clear()