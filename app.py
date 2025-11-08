from dash import Dash, dcc, html, Input, Output
import polars as pl

from visdash.config import CLEANED_PATH, MODEL_JSON_PATH
from visdash.io import load_listings, load_model_results
from visdash.transforms import listings_to_df, apply_filters, compute_kpis, compute_trend_df
from visdash.predict import estimate_price_label
from visdash.figures import (
    fig_scatter, fig_bar, fig_corr, fig_line, fig_heatmap,
    fig_feature_importance, render_model_metrics,
    fig_actual_vs_predicted, fig_regional_clustering
)

# ------------------------------------------------------------------
# Load Data & Model Once (Fast, Cached)
# ------------------------------------------------------------------
listings = load_listings(CLEANED_PATH)       # returns list[Listing]
df = listings_to_df(listings)               # Polars DataFrame
model_results = load_model_results(MODEL_JSON_PATH)

app = Dash(__name__, suppress_callback_exceptions=True)
app.title = "Unbiased Housing Price Dashboard"

record_count = df.height
data_status = f"Loaded {record_count:,} records | {'Model Connected' if model_results else 'Model Missing'}"

# Dropdown values (pure Polars)
state_options = (
    df.select(pl.col("state").cast(str))
      .unique()
      .sort(by="state")
      .to_series()
      .to_list()
)

# Numeric bounds (Polars)
price_min = float(df.select(pl.col("price").min()).item())
price_max = float(df.select(pl.col("price").max()).item())
bed_min   = int(df.select(pl.col("bed").min()).item())
bed_max   = int(df.select(pl.col("bed").max()).item())

# ------------------------------------------------------------------
# Layout
# ------------------------------------------------------------------
app.layout = html.Div([
    html.H1(app.title, style={'textAlign': 'center'}),
    html.Div(data_status, id='data-status', style={'textAlign':'center', 'color':'#2E86C1'}),
    html.Div([
        html.Label("Select State(s):"),
        dcc.Dropdown(
            id="state-dropdown",
            options=[{'label': s, 'value': s} for s in state_options],
            value=[], multi=True, placeholder="Select..."
        ),
        html.Br(),

        html.Label("Price Range ($):"),
        dcc.RangeSlider(
            id="price-slider",
            min=price_min, max=price_max,
            value=[price_min, price_max]
        ),
        html.Br(),

        html.Label("Minimum Beds:"),
        dcc.Slider(id="bed-slider", min=bed_min, max=bed_max, step=1, value=bed_min),
        html.Br(),

        html.Button("Reset Filters", id='reset-button', n_clicks=0),
    ], style={'width':'25%', 'display':'inline-block', 'verticalAlign':'top', 'padding':'20px'}),

    html.Div([
        html.Div([
            html.Div(id='median-price-card', style={'textAlign':'center'}),
            html.Div(id='median-size-card', style={'textAlign':'center'}),
            html.Div(id='listing-count-card', style={'textAlign':'center'}),
        ], style={'display':'flex','justifyContent':'space-around'}),

        html.Div(id='trend-summary', style={'textAlign':'center','fontStyle':'italic'}),

        dcc.Tabs([
            dcc.Tab(label='Market Overview', children=[
                dcc.Graph(id='scatter-plot'),
                dcc.Graph(id='bar-plot'),
                dcc.Graph(id='corr-plot'),
            ]),
            dcc.Tab(label='Price Trends & Density', children=[
                dcc.Graph(id='line-plot'),
                dcc.Graph(id='heatmap-plot'),
            ]),
            dcc.Tab(label='Predictive Simulator', children=[
                html.Div([
                    html.Label("Bedrooms:"), dcc.Slider(id='sim-bed', min=1, max=10, step=1, value=3),
                    html.Br(),

                    html.Label("Bathrooms:"), dcc.Slider(id='sim-bath', min=1, max=10, step=1, value=2),
                    html.Br(),

                    html.Label("Home Size (sqft):"),
                    dcc.Input(id='sim-size', type='number', value=2000, style={'width':'100%'}),
                    html.Br(), html.Br(),

                    html.Label("Lot Size (sqft):"),
                    dcc.Input(id='sim-lot', type='number', value=6000, debounce=True, style={'width':'100%'}),
                    html.Br(), html.Br(),

                    html.Label("City Population:"),
                    dcc.Input(id='sim-pop', type='number', value=200000, debounce=True, style={'width':'100%'}),
                    html.Br(), html.Br(),

                    html.Label("Latitude:"),
                    dcc.Input(id='sim-lat', type='number', value=37.5, debounce=True, style={'width':'100%'}),
                    html.Br(), html.Br(),

                    html.Label("Longitude:"),
                    dcc.Input(id='sim-lon', type='number', value=-95.5, debounce=True, style={'width':'100%'}),
                    html.Br(), html.Br(),

                    html.Label("State:"),
                    dcc.Dropdown(id='sim-state', options=[{'label': s, 'value': s} for s in state_options], value='Florida'),
                    html.Br(), html.Br(),
                    
                    html.Label("City:"),
                    dcc.Dropdown(
                        id='sim-city',
                        options=[{'label': c, 'value': c} for c in sorted(df.select(pl.col("city").cast(str)).unique().to_series().to_list())],
                        placeholder="Select City",
                    ),
                    html.Br(),
                    
                    html.Br(), html.Button("Estimate Price", id='predict-button', n_clicks=0),
                    html.Div(id='predicted-price-output', style={'marginTop':'20px','fontSize':'20px','fontWeight':'bold'})
                ], style={'maxWidth':'400px'})
            ]),
            dcc.Tab(label='Model Insights', children=[
                html.Div(id='model-metrics', style={'textAlign':'center','margin':'10px 0'}),
                dcc.Graph(id='fi-plot'),
            ]),
            dcc.Tab(label='Model Evaluation', children=[
                dcc.Graph(id='actual-vs-predicted'),
                dcc.Graph(id='regional-clustering'),
            ]),
        ])
    ], style={'width':'70%','display':'inline-block','padding':'20px'}),
])

# ------------------------------------------------------------------
# Callbacks (Filtering + Plotting)
# ------------------------------------------------------------------
@app.callback(
    Output('median-price-card','children'),
    Output('median-size-card','children'),
    Output('listing-count-card','children'),
    Output('trend-summary','children'),
    Output('scatter-plot','figure'),
    Output('bar-plot','figure'),
    Output('corr-plot','figure'),
    Output('line-plot','figure'),
    Output('heatmap-plot','figure'),
    Output('model-metrics','children'),
    Output('fi-plot','figure'),
    Output('actual-vs-predicted','figure'),
    Output('regional-clustering','figure'),
    Input('state-dropdown','value'),
    Input('reset-button','n_clicks'),
    Input('price-slider','value'),
    Input('bed-slider','value'),
)
def update_dashboard(states, reset_clicks, price_range, min_beds):
    sel_states = [] if reset_clicks else (states or [])
    rng = [price_min, price_max] if (reset_clicks or not price_range) else price_range
    mb = bed_min if (reset_clicks or min_beds is None) else int(min_beds)

    dff = apply_filters(df, sel_states, rng, mb)
    k = compute_kpis(dff)
    trend = compute_trend_df(dff)

    # Convert only at plotting time
    dff_pd = dff.to_pandas()
    trend_pd = trend.to_pandas()

    metrics_view = render_model_metrics(model_results)
    fi_fig = fig_feature_importance(model_results)
    
    actual_pred_fig = fig_actual_vs_predicted(dff_pd, model_results)
    cluster_fig = fig_regional_clustering(dff_pd, model_results)

    return (
        html.Div([html.H4("Median Price"), html.H3(f"${k['median_price']:,.0f}")]),
        html.Div([html.H4("Median Home Size"), html.H3(f"{k['median_size']:,.0f} sqft")]),
        html.Div([html.H4("Listings Count"), html.H3(f"{k['count']:,}")]),
        k['trend_text'],
        fig_scatter(dff_pd),
        fig_bar(dff_pd),
        fig_corr(dff_pd),
        fig_line(trend_pd),
        fig_heatmap(dff_pd),
        metrics_view,
        actual_pred_fig,
        cluster_fig,
        fi_fig,
    )

@app.callback(
    Output('predicted-price-output','children'),
    Input('predict-button','n_clicks'),
    Input('sim-bed','value'),
    Input('sim-bath','value'),
    Input('sim-size','value'),
    Input('sim-lot','value'),
    Input('sim-pop','value'),
    Input('sim-lat','value'),
    Input('sim-lon','value'),
    Input('sim-state','value'),
    Input('sim-city','value'),
)
def predict_home_value(n_clicks, bed, bath, size, lot_sqft, population, lat, lon, state, city):

    if not n_clicks or not model_results:
        return ""

    return estimate_price_label(
        bed=bed,
        bath=bath,
        sqft=size,
        latitude=lat,
        longitude=lon,
        population=population,
        lot_sqft=lot_sqft,
        state=state,
        city=city,
        model_results=model_results
    )

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)