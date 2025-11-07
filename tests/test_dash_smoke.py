from pathlib import Path
import runpy
import pytest

@pytest.mark.parametrize("module_path", ["app"])
def test_app_smoke(dash_duo, module_path, monkeypatch):
    # Patch config BEFORE importing app
    from visdash import config as cfg

    monkeypatch.setattr(
        cfg,
        "CLEANED_PATH",
        str(Path(cfg.DATA_DIR) / "cleaned_data_short.csv"),
        raising=False
    )
    monkeypatch.setattr(
        cfg,
        "MODEL_JSON_PATH",
        str(Path(cfg.DATA_DIR) / "model_results.json"),
        raising=False
    )

    root = Path(__file__).resolve().parents[1]
    ns = runpy.run_path(str(root / "app.py"))  # imports with patched paths

    dash_duo.start_server(ns["app"])

    dash_duo.wait_for_element("#data-status", timeout=10)