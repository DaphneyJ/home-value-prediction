from pathlib import Path
import runpy
import pytest

@pytest.mark.parametrize("module_path", ["app"])
def test_app_smoke(dash_duo, module_path, monkeypatch):
    from visdash import config as cfg

    test_cleaned = Path(cfg.VIS_ROOT) / "data" / "cleaned_data_short.csv"
    test_model = Path(cfg.PROJECT_ROOT) / "xgboost_model" / "model_results.json"

    monkeypatch.setattr(cfg, "CLEANED_PATH", str(test_cleaned), raising=False)
    monkeypatch.setattr(cfg, "MODEL_JSON_PATH", str(test_model), raising=False)

    root = Path(__file__).resolve().parents[1]
    ns = runpy.run_path(str(root / "app.py"))

    dash_duo.start_server(ns["app"])
    dash_duo.wait_for_element("#data-status", timeout=10)