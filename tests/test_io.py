# tests/test_io.py
import time
from pathlib import Path
from visdash.io import (
    load_cleaned_csv,
    load_housing_csv,
    merge_cleaned_housing,
    _cache_path_for,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLEANED = str(DATA_DIR / "cleaned_data_short.csv")
HOUSING = str(DATA_DIR / "housing_data_short.csv")

# --------------------------------------------------
# LOADERS
# --------------------------------------------------

def test_load_cleaned_full_schema():
    """Full cleaned_data.csv loads and matches schema."""
    cleaned = load_cleaned_csv(CLEANED)
    assert len(cleaned) > 0, "Expected non-empty cleaned dataset"

    r = cleaned[0]
    for f in ["price", "bed", "bath", "sqft", "population", "lot_sqft"]:
        assert getattr(r, f) is not None, f"{f} missing or None"
    for f in ["latitude", "longitude", "bed_x_bath"]:
        assert hasattr(r, f), f"{f} attribute missing"


def test_load_housing_full_data_creates_cache():
    """Full housing_data.csv should load quickly and produce a cache parquet."""
    rows = load_housing_csv(HOUSING)
    assert len(rows) > 0, "Expected non-empty housing dataset"

    cpath = _cache_path_for(HOUSING)
    assert cpath.exists(), "Expected parquet cache file to be created"
    assert cpath.stat().st_size > 0, "Parquet cache file should not be empty"


def test_housing_cache_reuse_speed():
    """Ensure cached parquet reload is fast."""
    cache = _cache_path_for(HOUSING)
    if not cache.exists():
        load_housing_csv(HOUSING)

    cache.touch()  # make cache newer than CSV
    start = time.time()
    rows = load_housing_csv(HOUSING)
    elapsed = time.time() - start
    assert len(rows) > 0
    assert elapsed < 5.0, f"Cached reload too slow: {elapsed:.2f}s"


def test_required_columns_present_in_full_housing():
    """Verify required fields exist in all valid housing rows."""
    rows = load_housing_csv(HOUSING)
    required = ["price", "bed", "bath", "house_size", "acre_lot", "city", "state", "zip_code"]

    for col in required:
        assert all(col in r for r in rows), f"Missing {col} in at least one row"


# --------------------------------------------------
# MERGING
# --------------------------------------------------

def test_merge_full_cleaned_and_housing():
    """Ensure merge works properly on full datasets."""
    cleaned = load_cleaned_csv(CLEANED)
    housing = load_housing_csv(HOUSING)
    merged = merge_cleaned_housing(cleaned, housing)

    assert len(merged) > 0, "Expected at least one merged listing"
    L = merged[0]

    for f in ["price", "bed", "bath", "sqft", "lot_sqft", "population", "city", "state", "zip_code"]:
        assert getattr(L, f) is not None, f"{f} missing after merge"

    assert not hasattr(L, "house_size")
    assert not hasattr(L, "acre_lot")
    
def test_lazy_scan_and_cache_speed(tmp_path):
    """Ensure lazy Polars scan loads fast and caching works."""
    from visdash.io import load_housing_csv, _cache_path_for
    from time import time

    cache_path = _cache_path_for(HOUSING)
    if cache_path.exists():
        cache_path.unlink()

    start = time()
    rows = load_housing_csv(HOUSING)
    cold_time = time() - start
    assert len(rows) > 0
    assert cold_time < 25, f"Cold lazy scan too slow ({cold_time:.2f}s)"

    start = time()
    rows2 = load_housing_csv(HOUSING)
    warm_time = time() - start
    assert warm_time < 5, f"Warm cache reload too slow ({warm_time:.2f}s)"
