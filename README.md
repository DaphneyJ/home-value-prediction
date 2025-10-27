# CSE-6242-Fall-2025-Project
Source Location for all files related CSE 6242 Group Project
# Real Estate Visualization Prototype

This visualization prototype is a data-driven dashboard built with Dash and Plotly to explore trends in the U.S. real estate market. It integrates two primary sources, cleaned_data_short.csv and housing_data_short.csv to visualize housing prices, home sizes, and geographic trends with ML model insights. 

It's ultimate goal is to provide a visual layer to connect the data ingestion layer with the machine learning analysis into a web interface

# How it works

1. Loads the two data sets. The cleaned data contains numeric and engineered features such as house_size, acre_lot, and population. Housing data contains categorical and location based attributes such as state, city, zip_code, and status. 
2. For ML insights, dashboard will load and visualize 
- Model Performance Metrics (R², RMSE, MAE, sample size) 
- Feature Importance Rankings (from SHAP values)
- Residual Error Distribution 

with goal of insight to prove how a predictive model performs and what features drive housing prices. 

# Visualizations

The app uses Plotly Dash to render charts in multiple tabs. The following are displayed

- Scatter Plot -> Price vs Home Size (Colored by State)
- Bar Chart -> Median Listing Price by State
- Heatmap -> Correlation between numeric features
- Trent Line -> Price trends based on home size
- Model Insights Tab -> ML Metrics and SHAP Feature Importance. 

# Filters and Controls

Users can interact with the data in multiple ways such as 

- State Dropdown - Can select one or more states
- Price Range Slider - Filter by price
- Minimum Beds Slider - Filter by bedroom count

# Technologies Used

- Frontend / Visualization: I used Dash for building interactive data apps and Plotly for interactive charts such as the scatter bar, heatmap etc. 
- Server / Deployment: I used Flash for spinning up the web server for Dash. 

# Next Steps
- Integrate Ingestion Pipeline to obtain final cleaned_data.csv after preprocessing, normalization, and data validation. 
- Integrate ML model metrics, feature importances, and diagnostics.

# Future Enhancements to work on 
- Auto Refresh when new ML results or cleaned data added to the pipeline
- Geographic visualization by zip code or state
- Historical Trends in previous sold dates
- Download Button for exporiting filtered dataset

## Environment Setup (Conda, Python 3.12)

This project is built and tested using Python 3.12 in a Conda environment.  
Follow the steps below to reproduce the environment and run the dashboard.

### 1. Create the Conda environment
From the project root (the folder with `requirements.txt`), run:

```
conda create -n visdash python=3.12 -y
```

Activate the environment
```
conda activate visdash
```

Make sure pip is up to date, then install everything from requirements.txt:
```
pip install --upgrade pip
pip install -r requirements.txt
```


### Running Locally 

- From the project root, navigate to the visualization directory and start the app:

```
cd visualization
python app.py
```

- You should see output similar to:

```
Dash is running on http://127.0.0.1:8050/
```

### Accessing the Dashboard

Once running, open your web browser and navigate to:

```
http://127.0.0.1:8050/
```

The app will load the merged dataset and render all charts interactively.




