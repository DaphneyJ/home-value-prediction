import pandas as pd
import plotly.express as px
import zipfile
from faicons import icon_svg
from shinywidgets import render_plotly
from typing import Optional, Tuple
from shiny import reactive
from shiny.express import input, render, ui

###------Reading Data------###

zip_folder = zipfile.ZipFile('realtor-data.zip.csv.zip')
housing_data = pd.read_csv(zip_folder.open('realtor-data.zip.csv'))

###------Formatting Data------###

# Drop unnecessary columns
housing_data.drop(columns=['brokered_by', 'prev_sold_date', 'street'], inplace=True)

# Filter non-US states out - keep DC
housing_data = housing_data[~housing_data['state'].isin(['', None, 'Puerto Rico', 'New Brunswick', 'Virgin Islands', 'Guam'])]

# Drop rows with null values
housing_data.dropna(inplace=True)

# Change column types appropriately (special handling for zip codes)
housing_data = housing_data.astype({
    'price': float,
    'bed': int,
    'bath': float,
    'acre_lot': float,
    'house_size': int
})

# Fill zip codes so they are 5 digits always: 100 -> 00100
housing_data['zip_code'] = housing_data['zip_code'].astype(int).astype(str).str.zfill(5)

###------Utility Functions------###

def get_statuses():
    return sorted(housing_data['status'].unique().tolist())

def get_price_range():
    return (float(housing_data['price'].min()), float(housing_data['price'].max()))

def get_bed_range():
    return (int(housing_data['bed'].min()), int(housing_data['bed'].max()))

def get_bath_range():
    return (float(housing_data['bath'].min()), float(housing_data['bath'].max()))

def get_acre_lot_range():
    return (float(housing_data['acre_lot'].min()), float(housing_data['acre_lot'].max()))

def get_cities():
    return sorted(housing_data['city'].unique().tolist())

def get_states():
    return sorted(housing_data['state'].unique().tolist())

def get_zip_codes():
    return sorted(housing_data['zip_code'].unique().tolist())

def get_house_size_range():
    return (int(housing_data['house_size'].min()), int(housing_data['house_size'].max()))

def filter_by_custom(
    df: pd.DataFrame,
    status_list: Optional[Tuple] = None,
    price_range: Optional[Tuple] = None,
    bed_range: Optional[Tuple] = None,
    bath_range: Optional[Tuple] = None,
    acre_lot_range: Optional[Tuple] = None,
    city_list: Optional[Tuple] = None,
    state_list: Optional[Tuple] = None,
    zip_code_list: Optional[Tuple] = None,
    house_size_range: Optional[Tuple] = None
):
    filtered = df.copy()
    
    # Apply filters using a more compact approach
    if status_list:
        filtered = filtered[filtered['status'].isin(status_list)]
    if price_range:
        min_price, max_price = sorted(price_range)
        filtered = filtered[(filtered['price'] >= min_price) & (filtered['price'] <= max_price)]
    if bed_range:
        min_bed, max_bed = sorted(bed_range)
        filtered = filtered[(filtered['bed'] >= min_bed) & (filtered['bed'] <= max_bed)]
    if bath_range:
        min_bath, max_bath = sorted(bath_range)
        filtered = filtered[(filtered['bath'] >= min_bath) & (filtered['bath'] <= max_bath)]
    if acre_lot_range:
        min_acre, max_acre = sorted(acre_lot_range)
        filtered = filtered[(filtered['acre_lot'] >= min_acre) & (filtered['acre_lot'] <= max_acre)]
    if city_list:
        filtered = filtered[filtered['city'].isin(city_list)]
    if state_list:
        filtered = filtered[filtered['state'].isin(state_list)]
    if zip_code_list:
        filtered = filtered[filtered['zip_code'].isin(zip_code_list)]
    if house_size_range:
        min_size, max_size = sorted(house_size_range)
        filtered = filtered[(filtered['house_size'] >= min_size) & (filtered['house_size'] <= max_size)]
    
    return filtered

# Create a reactive function to get filtered data (eliminates redundancy)
@reactive.calc
def get_filtered_data():
    return filter_by_custom(
        housing_data,
        status_list=input.status() if input.status() else None,
        price_range=(input.price_min(), input.price_max()) if input.price_min() is not None and input.price_max() is not None else None,
        bed_range=(input.bed_min(), input.bed_max()) if input.bed_min() is not None and input.bed_max() is not None else None,
        bath_range=(input.bath_min(), input.bath_max()) if input.bath_min() is not None and input.bath_max() is not None else None,
        acre_lot_range=(input.acre_min(), input.acre_max()) if input.acre_min() is not None and input.acre_max() is not None else None,
        city_list=input.city() if input.city() else None,
        state_list=input.state() if input.state() else None,
        zip_code_list=input.zip_code() if input.zip_code() else None,
        house_size_range=(input.house_size_min(), input.house_size_max()) if input.house_size_min() is not None and input.house_size_max() is not None else None
    )

###------Visualizations------###

ui.page_opts(title="Housing Data Dashboard")

# Input fields
with ui.sidebar():
    ui.input_selectize("status", "Filter by Status", choices=get_statuses(), multiple=True)
    ui.input_numeric("price_min", "Min Price ($)", value=get_price_range()[0], min=get_price_range()[0], max=get_price_range()[1], step=1000)
    ui.input_numeric("price_max", "Max Price ($)", value=get_price_range()[1], min=get_price_range()[0], max=get_price_range()[1], step=1000)
    ui.input_numeric("bed_min", "Min Beds", value=get_bed_range()[0], min=get_bed_range()[0], max=get_bed_range()[1], step=1)
    ui.input_numeric("bed_max", "Max Beds", value=get_bed_range()[1], min=get_bed_range()[0], max=get_bed_range()[1], step=1)
    ui.input_numeric("bath_min", "Min Baths", value=get_bath_range()[0], min=get_bath_range()[0], max=get_bath_range()[1], step=0.5)
    ui.input_numeric("bath_max", "Max Baths", value=get_bath_range()[1], min=get_bath_range()[0], max=get_bath_range()[1], step=0.5)
    ui.input_numeric("acre_min", "Min Acres", value=get_acre_lot_range()[0], min=get_acre_lot_range()[0], max=get_acre_lot_range()[1], step=0.1)
    ui.input_numeric("acre_max", "Max Acres", value=get_acre_lot_range()[1], min=get_acre_lot_range()[0], max=get_acre_lot_range()[1], step=0.1)
    ui.input_numeric("house_size_min", "Min Size (sqft)", value=get_house_size_range()[0], min=get_house_size_range()[0], max=get_house_size_range()[1], step=100)
    ui.input_numeric("house_size_max", "Max Size (sqft)", value=get_house_size_range()[1], min=get_house_size_range()[0], max=get_house_size_range()[1], step=100)
    ui.input_selectize("city", "Filter by City", choices=get_cities(), multiple=True)
    ui.input_selectize("state", "Filter by State", choices=get_states(), multiple=True)
    ui.input_selectize("zip_code", "Filter by Zip Code", choices=get_zip_codes(), multiple=True)

# Value boxes with shared reactive data
with ui.layout_column_wrap():
    @render.ui
    def median_price_box():
        filtered_data = get_filtered_data()
        median_price = filtered_data['price'].median()
        formatted_price = f"${median_price:,.0f}" if not pd.isna(median_price) else "No data"
        
        return ui.value_box(
            title="Current Median List Price",
            value=formatted_price,
            showcase=icon_svg("dollar-sign")
        )
    
    @render.ui
    def total_count_box():
        filtered_data = get_filtered_data()
        total_count = filtered_data['price'].count()
        formatted_count = f"{total_count:,.0f}" if total_count > 0 else "No data"

        return ui.value_box(
            title="Total Listings",
            value=formatted_count,
            showcase=icon_svg("list")
        )

with ui.layout_column_wrap():
    @render.ui
    def most_common_zip():
        filtered_data = get_filtered_data()
        most_common_zip = filtered_data['zip_code'].mode().iloc[0] if not filtered_data['zip_code'].mode().empty else "No data"

        return ui.value_box(
            title="Most Common Zip Code",
            value=most_common_zip,
            showcase=icon_svg("map-pin")
        )

    @render.ui
    def most_common_city():
        filtered_data = get_filtered_data()
        most_common_city = filtered_data['city'].mode().iloc[0] if not filtered_data['city'].mode().empty else "No data"

        return ui.value_box(
            title="Most Common City",
            value=most_common_city,
            showcase=icon_svg("building")
        )

    @render.ui
    def most_common_state():
        filtered_data = get_filtered_data()
        most_common_state = filtered_data['state'].mode().iloc[0] if not filtered_data['state'].mode().empty else "No data"

        return ui.value_box(
            title="Most Common State",
            value=most_common_state,
            showcase=icon_svg("flag")
        )

with ui.navset_card_underline(title="State Level Stats"):
    with ui.nav_panel("Plot", icon=icon_svg("chart-column")):
        @render_plotly
        def list_price_plot():
            filtered_data = get_filtered_data()
            
            # Debug info
            print(f"Filtered data has {len(filtered_data)} rows")
            if len(filtered_data) == 0:
                print("No data after filtering!")

            # Group and get median for by state and reset index
            price_grouped = filtered_data.groupby('state')['price'].median().reset_index()

            # Create vertical bar chart
            fig = px.bar(price_grouped, 
                         x='state', 
                         y='price', 
                         orientation='v',
                         labels={'price': 'Median Home Price', 'state': 'State'},
                         title='Median Home Price by State')

            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            return fig

    with ui.nav_panel("Table", icon=icon_svg("table")):
        @render.data_frame
        def for_sale_table():
            filtered_data = get_filtered_data()

            # Group and aggregate relevant columns with relevant statistics
            grouped_data_count = filtered_data.groupby('state').size().reset_index(name='Number of Homes')
            grouped_data_price = filtered_data.groupby('state')['price'].median().reset_index(name='Median Price')
            grouped_data_beds = filtered_data.groupby('state')['bed'].median().reset_index(name='Median Bedrooms')
            grouped_data_baths = filtered_data.groupby('state')['bath'].median().reset_index(name='Median Bathrooms')
            grouped_data_acre_lot = filtered_data.groupby('state')['acre_lot'].median().round(2).reset_index(name='Median Acre Lot')
            grouped_data_house_size = filtered_data.groupby('state')['house_size'].median().reset_index(name='Median House Size')

            # Merge all grouped dataframes by state
            grouped_data = grouped_data_count\
                .merge(grouped_data_price, on='state')\
                .merge(grouped_data_beds, on='state')\
                .merge(grouped_data_baths, on='state')\
                .merge(grouped_data_acre_lot, on='state')\
                .merge(grouped_data_house_size, on='state')

            # Rename state column to account for D.C.
            grouped_data.rename(columns={'state': 'State / Federal District'}, inplace=True)

            return render.DataGrid(grouped_data)