# CSE-6242-Fall-2025-Project
Source Location for all files related CSE 6242 Group Project

## Project Objective

Our project aims to predict real estate prices using housing listings scraped from Realtor.com (posted on kaggle). 
Our goal is to model the factors that drive home values using features such as location, square footage, number of beds/baths, and lot size.
We implemented a full machine learning pipeline including data cleaning, feature engineering, and modeling to predict sale prices. 
The pipeline feeds into an interactive Dash Plotly visualization that allows users to explore predicted vs actual pricing trends by city, square footage, and other metrics. 


## Setup
- **Prerequisites:** Python 3.11 ONLY
    - Download Python 3.11 either at the [website](https://www.python.org/downloads/) or using `conda install python=3.11`
1. Begin by cloning this repository to your local machine in a separate folder from other projects. 
2. Open the project using an IDE of choice. (We used VSCode)
3. Open a new terminal in you IDE. (We used GitBash)
4. Create a virtual environment. `python3.11 -m venv cse6242` or `py -3.11 -m venv cse6242` (Windows)
5. Activate the environment.
- Windows (GitBash): `source cse6242/Scripts/activate`
- Windows (Command Prompt): `cse6242\Scripts\activate.bat`
- Windows (PowerShell): `cse6242\Scripts\Activate.ps1`
- Mac/Linux: `source cse6242/bin/activate`
- * Note that Virtualenv inherits the system Python by default for Mac/Linux users. Users must create the environment explicitly with Python 3.11.
6. Upgrade Pip & Install required packages - this will take a while:
   `pip install --upgrade pip` &
   `pip install -r requirements.txt`

## To Run the Interactive Dashboard
To run the interactive web dashboard:

1. Navigate to the visualization directory:
       `cd visualization`

2. Ensure package is installed in editable mode. Be sure that pip install -r requirements.txt has been ran prior:
       `pip install -e .`

3. Start the Dash application:
       `python app.py`

4. Open your web browser and go to:
       `http://127.0.0.1:8050/`

5. The displayed dashboard includes interactive components such as
- Scatter plots for price vs. home size
- Bar charts of median listing price by state
- Heatmaps of feature correlations
- Trend lines for price patterns
- Model Diagnostics and SHAP feature importance.
- Filters by state, price range, bedrooms, and more.

## To Run the XGBoost or Alternative Models
To run these Machine Learning models:

1. Ensure that the Jupyter notebook extension is enabled in your choice of IDE and also run the following script to register the kernel `python -m ipykernel install --user --name=cse6242 --display-name "Python 3.11 (cse6242)"`.

2. Navigate to the specific model directory:
       `cd alternative_models` or 
       `cd xgboost_model`

3. In the terminal, run the following:
       `jupyer notebook`

4. Open the web browser and go to: `http://localhost:8888/tree?`

5. Select the appropriate Jupyter notebook by double-clicking on the file.

6. Select the kernel named "Python 3.11 (cse6242)".

7. In the "Run" tab, click on "Run All Cells" and wait for the kernel to finish before looking at the output.
    - The XGBoost model uses the cached hyper-tuned parameters from the initial tuning due to the full process taking ~ 1 hour.
    - If you prefer to run the full process, simply delete the `best_params.json` file, but be aware, this will take a long time. We tried to further optimize but that would require GPU-enabled devices when most of us had CPU devices.
8. [OPTIONAL] To view the XGBoost tree, close the Jupyter notebook, and in the terminal inside the `xgboost_model` directory run `start xgboost_tree.html`. The tree will take a few minutes to load.

## 1. Dataset Overview

### Dataset
- **File:** `realtor-data.csv`  
- **Rows:** 2,226,382 entries  
- **Cleaned Rows:** 593,176 entries
- **Columns:** 12  

#### Column Descriptions

| Column        | Type       | Description                                                                |
|---------------|-----------|-----------------------------------------------------------------------------|
| brokered_by   | categorical | Encoded agency/broker due to privacy policy                               |
| status        | categorical | Housing status: `ready for sale` or `ready to build`                      |
| price         | numeric   | Listing price or recently sold price                                        |
| bed           | numeric   | Number of bedrooms                                                          |
| bath          | numeric   | Number of bathrooms                                                         |
| acre_lot      | numeric   | Total land area in acres                                                    |
| street        | categorical | Encoded street address due to privacy policy                              |
| city          | string    | City name                                                                   |
| state         | string    | State name                                                                  |
| zip_code      | string    | Postal code of the property                                                 | 
| house_size    | numeric   | Living area / building space in square feet                                 |
| prev_sold_date| date      | Date the property was previously sold (if applicable)                       |

#### Acknowledgements
- Data was downloaded from [kaggle.com](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset/data)

## 2. Cleaning Steps
1. Filtering for sold listings
    * Only used properties with status = sold to reflect true market value
2. Handling missing values:
    * Predictive imputation using Random Forest and gridsearchcv for bed, bath, sqft, acreage.
        * Captures relationships between features (e.g., larger houses tend to have more beds/baths).
3. Outlier handling:
    * Removed extreme price outliers using IQR (1.5*(Q3-Q1)) to focus on typical houses.
        * Very high-priced properties often reflect luxury finishes or views rather than size/bed/bath.

## 3. Feature Engineering
1. Geographic features:
    * Replaced City/State/Zip with longitude and latitude to preserve spatial relationships and reduce dimensionality and sparsity from not needing to encode.
2. Interaction features:
    * bed_x_bath – Captures effects of how beds/baths depend on the other for house value. It is more desirable to have many of both rather than many of one but few of the other
    * bath_per_bed – luxury homes usually have a higher ratio of bath per bed
3. Additional features:
    * population – reflects population in ZIP code.
    * lot_sqft – converted from acreage to put house and lot size on the same scale.

## 4. Validation
* No missing values
* bed $\ge$ 0, bath $\ge$ 0, sqft > 0, price > 0
* bed_x_bath $\ge$ bed, bath_per_bed $\le$ 1

## 5. Final Table Description

| Column       | Type     | Description                |
| ------------ | -------- | -------------------------- |
| price        | float    | Sold price                 |
| bed          | float    | Number of bedrooms         |
| bath         | float    | Number of bathrooms        |
| sqft         | float    | Living area in square feet |
| latitude     | float    | Latitude coordinate        |
| longitude    | float    | Longitude coordinate       |
| city         | string   | City name                  |
| state        | string   | State name                 |
| zip          | string   | Postal Code                |
| bed_x_bath   | float    | Interaction: `bed * bath`  |
| population   | int      | Zip population             |
| lot_sqft     | float    | Lot size in square feet    |
| bath_per_bed | float    | Ratio: `bath / bed`        |
| city_state   | string   | Combined City, State name  |


## Team Members
- Tyson Tran (Data Cleaning, Feature Engineering)
- Daphney Jacques (Data Pipeline, Data Processing)
- Daniel Sos (Modeling, Deployment, Infrastructure)
- Sunjay Kolakeri (Visualization, Front-End)
- John Miles (Project Management, Documentation, Integration)