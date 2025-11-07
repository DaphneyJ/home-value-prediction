# visdash/io.py
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List

import polars as pl

from .config import CLEANED_PATH, MODEL_JSON_PATH
from .models import Listing

logger = logging.getLogger(__name__)

_PARQUET_SUFFIX = ".fast.parquet"


def _cache_path_for(csv_path: str | Path) -> Path:
    return Path(csv_path).with_suffix(_PARQUET_SUFFIX)


@lru_cache(maxsize=2)
def load_listings(path: str = CLEANED_PATH) -> List[Listing]:
    """
    Load cleaned listings as validated Pydantic Listing objects.
    Uses a Polars parquet cache for fast reload.

    Returns
    -------
    List[Listing]
        A list of validated Listing model instances.
    """
    path = Path(path)
    cache_path = _cache_path_for(path)

    # Always produce parquet cache if missing
    if cache_path.exists():
        logger.info(f"Loading from cached parquet: {cache_path}")
        df = pl.read_parquet(cache_path)
    else:
        logger.info(f"Loading CSV via Polars: {path}")
        df = pl.read_csv(
            path,
            null_values=["", "null", "nan", "na", "none"],
            infer_schema_length=5000,   # robust for large datasets
        )
        logger.info(f"Creating cache: {cache_path}")
        df.write_parquet(cache_path)

    # ---- Validate into Pydantic Listing objects ----
    records: List[Listing] = []
    for row in df.to_dicts():
        try:
            records.append(Listing.model_validate(row))
        except Exception:
            # silently skip malformed rows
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