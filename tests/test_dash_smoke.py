# tests/test_dash_smoke.py
from pathlib import Path
import runpy
import pytest

@pytest.mark.parametrize("module_path", ["app"])
def test_app_smoke(dash_duo, module_path, monkeypatch):
    # point app at small test files BEFORE executing app.py
    from visdash import config as cfg
    data_dir = Path(__file__).resolve().parents[1] / "data"
    monkeypatch.setattr(cfg, "CLEANED_PATH", str(data_dir / "cleaned_data_short.csv"), raising=False)
    monkeypatch.setattr(cfg, "HOUSING_PATH", str(data_dir / "housing_data_short.csv"), raising=False)
    monkeypatch.setattr(cfg, "MODEL_JSON_PATH", str(data_dir / "model_results.json"), raising=False)

    root = Path(__file__).resolve().parents[1]
    ns = runpy.run_path(str(root / "app.py"))  # imports with patched paths
    dash_duo.start_server(ns["app"])

    # wait for existence (not equality) with a modest timeout
    dash_duo.wait_for_element("#data-status", timeout=10)