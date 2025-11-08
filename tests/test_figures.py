# tests/test_figures.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html

from visdash.figures import (
    fig_scatter,
    fig_bar,
    fig_corr,
    fig_line,
    fig_heatmap,
    fig_feature_importance,
    render_model_metrics,
    fig_actual_vs_predicted,
    fig_regional_clustering,
)

def _toy_df():
    return pd.DataFrame({
        "state": ["FL", "FL", "CA", "CA"],
        "price": [100_000, 2_000_000, 300_000, 5_000_000],
        "bed": [2, 3, 2, 5],
        "bath": [1.0, 2.0, 1.0, 4.0],
        "sqft": [900, 1800, 1200, 4000],
        "lot_sqft": [3000.0, 6000.0, 4000.0, 10000.0],
        "city": ["A", "A", "B", "B"],
        "zip_code": ["11111", "11111", "22222", "22222"],
        "status": ["for_sale"] * 4,
        "population": [1, 2, 3, 4],
    })


def _trend_df():
    return pd.DataFrame({
        "sqft": [1000, 2000, 3000],
        "price": [200_000, 400_000, 600_000],
    })


def _model_results_basic():
    return {
        "metrics": {"rmse": 1000, "mae": 500, "r2": 0.8765},
        "feature_importance": [
            {"feature": "house_size", "mean_abs_shap": 0.8},
            {"feature": "bed",        "mean_abs_shap": 0.2},
            {"feature": "bath",       "mean_abs_shap": 0.4},
        ],
        "model_summary": {"features_used": ["house_size", "bed", "bath"]},
    }
    
def _mock_model_results_for_eval():
    return {
        "metrics": {"rmse": 80000, "mae": 60000, "r2": 0.72},
        "model_summary": {"features_used": ["sqft", "state", "city"]},
        "feature_importance": [
            {"feature": "sqft", "mean_abs_shap": 0.4},
            {"feature": "state", "mean_abs_shap": 0.5},
            {"feature": "city", "mean_abs_shap": 0.1},
        ],
    }



def _flatten_text(node):
    """Flatten dash component text for easy contains checks."""
    if isinstance(node, (str, int, float)):
        return [str(node)]
    if hasattr(node, "children"):
        ch = node.children
        if ch is None:
            return []
        if isinstance(ch, (list, tuple)):
            out = []
            for c in ch:
                out.extend(_flatten_text(c))
            return out
        return _flatten_text(ch)
    return []

def test_fig_scatter_smoke():
    df = _toy_df()
    fig = fig_scatter(df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    assert fig.data[0].type == "scatter"
    assert "Price vs Home Size (sqft)" in (fig.layout.title.text or "")

def test_fig_bar_median_order():
    df = _toy_df()
    fig = fig_bar(df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    trace = fig.data[0]

    med = (
        df.groupby("state", observed=False)["price"]
        .median()
        .sort_values(ascending=False)
    )

    assert list(trace.x) == list(med.index)

    assert list(trace.y) == list(med.values)

def test_fig_corr_heatmap_present():
    df = _toy_df()
    fig = fig_corr(df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"


def test_fig_corr_not_enough_features_returns_annotation():
    df = pd.DataFrame({"price": [1, 2, 3]})
    fig = fig_corr(df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0
    assert fig.layout.annotations and "Not enough" in fig.layout.annotations[0].text

def test_fig_line_trend_smoke():
    trend = _trend_df()
    fig = fig_line(trend)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    tr = fig.data[0]
    assert tr.type == "scatter"
    assert list(tr.x) == list(trend["sqft"])
    assert list(tr.y) == list(trend["price"])
    assert (fig.layout.xaxis.title.text or "").startswith("Home Size")
    assert "Average" in (fig.layout.title.text or "")

def test_fig_heatmap_smoke():
    df = _toy_df()
    fig = fig_heatmap(df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].type == "histogram2d"
    assert "Home Size vs Price Density" in (fig.layout.title.text or "")

def test_fig_feature_importance_basic():
    fig = fig_feature_importance(_model_results_basic())
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    tr = fig.data[0]
    assert list(tr.x) == ["house_size", "bath", "bed"]
    assert list(tr.y) == [0.8, 0.4, 0.2]
    assert "Feature Importance" in (fig.layout.title.text or "")


def test_fig_feature_importance_empty_returns_blank():
    fig = fig_feature_importance({})
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0


def test_fig_feature_importance_bad_format_returns_blank():
    bad = {"feature_importance": [{"name": "x1", "value": 0.9}]}
    fig = fig_feature_importance(bad)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0

def test_render_model_metrics_basic():
    comp = render_model_metrics(_model_results_basic())
    assert isinstance(comp, html.Div)
    text = " ".join(_flatten_text(comp))

    assert "RMSE" in text and "MAE" in text and "R²" in text
    assert ("0.877" in text) or ("0.876" in text)
    assert "Features used:" in text
    assert "house_size" in text and "bed" in text and "bath" in text


def test_render_model_metrics_unavailable():
    comp = render_model_metrics({})
    text = comp.children if isinstance(comp.children, str) else " ".join(_flatten_text(comp))
    assert "unavailable" in text.lower()
    
def test_fig_actual_vs_predicted_smoke():
    df = _toy_df().copy()
    model_results = _mock_model_results_for_eval()

    fig = fig_actual_vs_predicted(df, model_results)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    assert fig.data[0].type in ("scatter", "scattergl")

    title = fig.layout.title.text or ""
    assert "Actual" in title or "Predicted" in title
    
def test_fig_regional_clustering_smoke():
    df = _toy_df().copy()
    model_results = _mock_model_results_for_eval()

    df["latitude"] = [27.7, 27.7, 37.3, 37.3]
    df["longitude"] = [-82.6, -82.6, -122.0, -122.0]

    fig = fig_regional_clustering(df, model_results)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1

    first_trace = fig.data[0].type
    assert first_trace in ("scattermapbox", "scattergeo", "scatter"), \
        f"Unexpected trace type: {first_trace}"

    assert (fig.layout.title.text or "") != ""

