# visdash/io.py
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List

import polars as pl
import zipfile

from visdash.config import (
    CLEANED_PATH,
    MODEL_JSON_PATH,
    DATA_ZIP_PATH,
    DATA_CLEANING_DIR,
    STATE_PPS_PATH,
    CITY_PPS_PATH,
    ZIP_PPS_PATH,
)
from visdash.models import Listing

logger = logging.getLogger(__name__)

_PARQUET_SUFFIX = ".fast.parquet"


def _cache_path_for(csv_path: str | Path) -> Path:
    return Path(csv_path).with_suffix(_PARQUET_SUFFIX)

def _ensure_extracted(path: str | Path):
    """Ensure the CSV exists; if missing, try extracting Data.zip."""
    if os.path.exists(path):
        return
    if os.path.exists(DATA_ZIP_PATH):
        with zipfile.ZipFile(DATA_ZIP_PATH, 'r') as z:
            z.extractall(os.path.dirname(DATA_CLEANING_DIR))
    else:
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            f"Also could not find Data.zip at: {DATA_ZIP_PATH}"
        )

@lru_cache(maxsize=2)
def load_listings(path: str = CLEANED_PATH) -> List[Listing]:
    """
    Load cleaned listings as validated Pydantic Listing objects.
    Uses a Polars parquet cache for fast reload.
    """
    path = Path(path)
    cache_path = _cache_path_for(path)

    if cache_path.exists():
        logger.info(f"Loading from cached parquet: {cache_path}")
        df = pl.read_parquet(cache_path)

    else:
        logger.info(f"Loading CSV via Polars: {path}")
        if not os.path.exists(CLEANED_PATH):
            if os.path.exists(DATA_ZIP_PATH):
                logger.warning(f"{CLEANED_PATH} not found; extracting from {DATA_ZIP_PATH}...")
                with zipfile.ZipFile(DATA_ZIP_PATH, 'r') as z:
                    z.extractall(os.path.dirname(DATA_CLEANING_DIR))
            else:
                raise FileNotFoundError(
                    f"Neither {CLEANED_PATH} nor {DATA_ZIP_PATH} found.\n"
                    f"Expected data in: {DATA_CLEANING_DIR}\n"
                )
        df = pl.read_csv(
            path,
            null_values=["", "null", "nan", "na", "none"],
            infer_schema_length=5000,
            dtypes={
                "zip": pl.Utf8,
            }
        )

        if "zip" in df.columns:
            df = df.with_columns(
                pl.col("zip")
                    .cast(pl.Utf8)
                    .str.pad_start(5, "0")
            )

        logger.info(f"Creating cache: {cache_path}")
        df.write_parquet(cache_path)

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
    path = Path(path)
    if not path.exists():
        logger.warning(f"Model results not found at: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
@lru_cache(maxsize=2)
def load_state_pps(path: str | Path = STATE_PPS_PATH) -> pl.DataFrame:
    _ensure_extracted(path)
    return pl.read_csv(path)

@lru_cache(maxsize=2)
def load_city_pps(path: str | Path = CITY_PPS_PATH) -> pl.DataFrame:
    _ensure_extracted(path)
    return pl.read_csv(path)

@lru_cache(maxsize=2)
def load_zip_pps(path: str | Path = ZIP_PPS_PATH) -> pl.DataFrame:
    _ensure_extracted(path)
    return pl.read_csv(path)