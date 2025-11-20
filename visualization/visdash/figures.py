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
        hover_data=[c for c in ["city", "zip", "bed", "bath"] if c in dff.columns],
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

    fig = ff.create_annotated_heatmap(
        z=np.round(corr.values, 2),
        x=list(corr.columns),
        y=list(corr.index),
        colorscale="Blues",
    )

    fig.update_layout(
        title="Feature Correlation Heatmap",
        xaxis_title="Features",
        yaxis_title="Features",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig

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
    """Return a bar chart of feature importances from model_results."""
    feats = (model_results or {}).get("feature_importance", []) or []
    if not feats:
        return go.Figure()
    df = pd.DataFrame(feats)

    if "mean_abs_shap" in df.columns:
        shap_col = "mean_abs_shap"
    elif "mean_shap" in df.columns:
        shap_col = "mean_shap"
    else:
        return go.Figure()

    if "feature" not in df.columns:
        return go.Figure()

    df = df.sort_values(shap_col, ascending=False)

    return px.bar(
        df,
        x="feature",
        y=shap_col,
        title="Feature Importance (mean SHAP)",
        labels={"feature": "Feature", shap_col: "Mean SHAP"},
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
    
def fig_actual_vs_predicted(dff: pd.DataFrame, model_results: dict) -> go.Figure:
    """
    Actual vs Predicted with sensible limits:
    - clip negative values to 0
    - cap ranges by the 99th percentile to avoid outlier-driven axes
    - force both axes to start at zero
    """
    df = dff.dropna(subset=["price", "sqft"]).copy()

    df["predicted"] = df.apply(
        lambda r: estimate_price_value(
            bed=r.get("bed", 0), bath=r.get("bath", 0), sqft=r.get("sqft", 0),
            lot_sqft=r.get("lot_sqft", 0), population=r.get("population", 0),
            latitude=r.get("latitude", 0), longitude=r.get("longitude", 0),
            state=r.get("state"), city=r.get("city"),
            zip=r.get("zip"),
            model_results=model_results
        ),
        axis=1,
    )

    df["price"] = df["price"].clip(lower=0)
    df["predicted"] = df["predicted"].clip(lower=0)

    p_actual = float(np.nanpercentile(df["price"], 99)) if len(df) else 0.0
    p_pred   = float(np.nanpercentile(df["predicted"], 99)) if len(df) else 0.0
    lim = max(p_actual, p_pred, 1.0)
    pad = lim * 0.05
    hi = lim + pad

    fig = px.scatter(
        df, x="price", y="predicted", color="state",
        hover_data=[c for c in ["city", "zip", "sqft", "bed", "bath"] if c in df.columns],
        title="Actual vs Predicted Home Prices",
        labels={"price": "Actual Price ($)", "predicted": "Predicted Price ($)"},
        opacity=0.6,
    )

    fig.add_shape(
        type="line", x0=0, y0=0, x1=hi, y1=hi,
        line=dict(color="black", dash="dash", width=2),
        xref="x", yref="y"
    )

    fig.update_layout(
        xaxis=dict(rangemode="tozero", range=[0, hi], title="Actual Price ($)"),
        yaxis=dict(rangemode="tozero", range=[0, hi], title="Predicted Price ($)"),
        height=520,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def fig_regional_clustering(dff: pd.DataFrame, model_results: dict) -> go.Figure:
    """
    Map of percent error; keeps the US nicely framed.
    """
    df = dff.dropna(subset=["latitude", "longitude", "price"]).copy()

    df["predicted"] = df.apply(
        lambda r: estimate_price_value(
            bed=r.get("bed", 0), bath=r.get("bath", 0), sqft=r.get("sqft", 0),
            lot_sqft=r.get("lot_sqft", 0), population=r.get("population", 0),
            latitude=r.get("latitude", 0), longitude=r.get("longitude", 0),
            state=r.get("state"), city=r.get("city"),
            zip=r.get("zip"),
            model_results=model_results
        ),
        axis=1,
    )

    df["error_pct"] = ((df["predicted"] - df["price"]) / df["price"]).clip(-1.0, 1.0)

    fig = px.scatter_mapbox(
        df, lat="latitude", lon="longitude",
        color="error_pct", size="sqft",
        hover_data=[c for c in ["city", "state", "zip", "price", "predicted"] if c in df.columns],
        color_continuous_scale="RdBu_r",
        mapbox_style="carto-positron",
        title="Regional Prediction Error Clustering",
    )

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            center={"lat": 39.5, "lon": -98.35},
            zoom=3.1,
        ),
        height=620,
        margin=dict(l=10, r=10, t=60, b=10),
        coloraxis_colorbar=dict(title="Error (%)", tickformat=".0%"),
    )
    return fig
