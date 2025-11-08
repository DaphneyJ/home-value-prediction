# visdash/figures.py
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from dash import html
from visdash.predict import estimate_price_value

def fig_scatter(dff: pd.DataFrame) -> go.Figure:
    data = dff.dropna(subset=["sqft", "price"])
    return px.scatter(
        data, x="sqft", y="price", color="state",
        hover_data=[c for c in ["city", "zip_code", "bed", "bath"] if c in dff.columns],
        title="Price vs Home Size (sqft)",
    )

def fig_bar(dff: pd.DataFrame) -> go.Figure:
    grouped = (
        dff.groupby("state", observed=False)["price"]
        .median()
        .reset_index()
        .sort_values("price", ascending=False)
    )
    return px.bar(
        grouped,
        x="state",
        y="price",
        title="Median Listing Price by State",
        labels={"price": "Median Price ($)", "state": "State"},
    )

def fig_corr(dff: pd.DataFrame) -> go.Figure:
    cols = [c for c in ["price","bed","bath","lot_sqft","sqft","population"] if c in dff.columns]
    if len(cols) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Not enough numeric features for correlations.", showarrow=False)
        return fig
    corr = dff[cols].corr(numeric_only=True)
    return ff.create_annotated_heatmap(
        z=np.round(corr.values, 2),
        x=list(corr.columns),
        y=list(corr.index),
        colorscale="Blues",
    )

def fig_line(trend_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=trend_df["sqft"],
            y=trend_df["price"],
            mode="lines+markers",
            name="Average Price Trend",
        )
    )
    fig.update_layout(
        title="Average Home Price vs Size",
        xaxis_title="Home Size (sqft)",
        yaxis_title="Average Price ($)",
    )
    return fig

def fig_heatmap(dff: pd.DataFrame) -> go.Figure:
    data = dff.dropna(subset=["sqft","price"])
    fig = px.density_heatmap(data, x="sqft", y="price",    
        nbinsx=50,
        nbinsy=50,
        color_continuous_scale="Blues",
        title="Home Size vs Price Density",
    )
    fig.update_layout(xaxis_title="Home Size (sqft)", yaxis_title="Price ($)")
    return fig

def fig_feature_importance(model_results: dict) -> go.Figure:
    """Horizontal bar chart for feature importance (SHAP or generic)."""
    fi = (model_results or {}).get("feature_importance") or []
    if not fi:
        fig = go.Figure()
        fig.add_annotation(text="No feature importance available.", showarrow=False)
        return fig

    df = pd.DataFrame(fi)
    value_col = "mean_abs_shap" if "mean_abs_shap" in df.columns else (
        "importance" if "importance" in df.columns else None
    )
    if value_col is None or "feature" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Unrecognized feature importance format.", showarrow=False)
        return fig

    df = df.sort_values(value_col, ascending=True)
    return px.bar(
        df,
        x=value_col,
        y="feature",
        orientation="h",
        title="Feature Importance",
        labels={value_col: value_col.replace("_", " ").title(), "feature": "Feature"},
    )
    
def fig_feature_importance(model_results: dict) -> go.Figure:
    """Return a bar chart of feature importances from model_results."""
    feats = (model_results or {}).get("feature_importance", []) or []
    if not feats:
        return go.Figure()
    df = pd.DataFrame(feats)
    if "feature" not in df.columns or "mean_abs_shap" not in df.columns:
        return go.Figure()
    df = df.sort_values("mean_abs_shap", ascending=False)
    return px.bar(
        df,
        x="feature",
        y="mean_abs_shap",
        title="Feature Importance (mean |SHAP|)",
        labels={"feature": "Feature", "mean_abs_shap": "Mean |SHAP|"},
    )

def render_model_metrics(model_results: dict):
    """
    Return a ready-to-mount html.Div with RMSE / MAE / R² and the features used.
    Keeps all presentation details out of app.py.
    """
    if not model_results:
        return html.Div("Model insights unavailable.", style={"fontStyle": "italic"})

    metrics = model_results.get("metrics", {}) or {}
    rmse = metrics.get("rmse", "—")
    mae  = metrics.get("mae",  "—")
    r2   = metrics.get("r2",   "—")
    feats = model_results.get("model_summary", {}).get("features_used", []) or []

    def _fmt_num(x):
        if isinstance(x, (int, float)):
            return f"{x:,.3f}" if isinstance(x, float) and not float(x).is_integer() else f"{x:,}"
        return x

    return html.Div([
        html.Div([
            html.Div([html.H4("RMSE"), html.H3(_fmt_num(rmse))], style={"padding": "8px"}),
            html.Div([html.H4("MAE"),  html.H3(_fmt_num(mae))],  style={"padding": "8px"}),
            html.Div([html.H4("R²"),   html.H3(_fmt_num(r2))],   style={"padding": "8px"}),
        ], style={"display": "flex", "gap": "16px", "justifyContent": "center", "flexWrap": "wrap"}),
        html.Div(f"Features used: {', '.join(feats) if feats else '—'}", style={"marginTop":"8px","fontStyle":"italic"}),
    ], style={"margin":"8px 0"})
    
def fig_actual_vs_predicted(dff, model_results):
    """
    Scatter plot of Actual vs Predicted Prices with identity line.
    Requires columns: bed, bath, sqft, lot_sqft, population, latitude, longitude, state, city, price
    """
    df = dff.dropna(subset=["price", "sqft"]).copy()

    df["predicted"] = df.apply(
        lambda r: estimate_price_value(
            bed=r.get("bed", 0), bath=r.get("bath", 0), sqft=r.get("sqft", 0),
            lot_sqft=r.get("lot_sqft", 0), population=r.get("population", 0),
            latitude=r.get("latitude", 0), longitude=r.get("longitude", 0),
            state=r.get("state"), city=r.get("city"), model_results=model_results
        ),
        axis=1,
    )

    fig = px.scatter(
        df, x="price", y="predicted", color="state",
        hover_data=["city", "sqft", "bed", "bath"],
        title="Actual vs Predicted Home Prices",
        labels={"price": "Actual Price ($)", "predicted": "Predicted Price ($)"}
    )

    max_val = max(df["price"].max(), df["predicted"].max())
    fig.add_trace(go.Line(x=[0, max_val], y=[0, max_val], line=dict(color="black", dash="dash")))

    fig.update_layout(height=500)
    return fig

def fig_regional_clustering(dff, model_results):
    """
    Map showing prediction error clusters by latitude/longitude.
    Negative error = undervalued predictions, positive = overvalued.
    """
    df = dff.dropna(subset=["latitude", "longitude", "price"]).copy()

    df["predicted"] = df.apply(
        lambda r: estimate_price_value(
            bed=r.get("bed", 0), bath=r.get("bath", 0), sqft=r.get("sqft", 0),
            lot_sqft=r.get("lot_sqft", 0), population=r.get("population", 0),
            latitude=r.get("latitude", 0), longitude=r.get("longitude", 0),
            state=r.get("state"), city=r.get("city"), model_results=model_results
        ),
        axis=1,
    )

    df["error_pct"] = (df["predicted"] - df["price"]) / df["price"]

    fig = px.scatter_mapbox(
        df, lat="latitude", lon="longitude",
        color="error_pct",
        size="sqft",
        hover_data=["city", "state", "price", "predicted"],
        color_continuous_scale="RdBu_r",
        mapbox_style="carto-positron",
        zoom=3,
        title="Regional Prediction Error Clustering",
    )

    fig.update_layout(height=600)
    return fig
