DESCRIPTION

This package provides a comprehensive real estate price analysis and prediction system for the U.S. housing market. The project processes over 2.2 million housing records, applies advanced data cleaning and feature engineering techniques, and builds predictive models using XGBoost to estimate housing prices based on property characteristics and geographic location.

The system consists of three main components: (1) a data cleaning pipeline that handles missing values through predictive imputation, removes outliers, and engineers meaningful features including geographic coordinates, population data, and interaction terms; (2) machine learning models including XGBoost, Linear Regression, and Decision Tree implementations that predict housing prices with validated performance metrics; and (3) an interactive Dash-based web dashboard that visualizes price trends, geographic patterns, model performance metrics, and SHAP feature importance rankings.

The project enables users to explore housing market dynamics, understand key price drivers, and make data-driven predictions for real estate valuation. It is designed for data analysts, real estate professionals, and researchers interested in housing market analysis.


INSTALLATION

Prerequisites: Python 3.11 or 3.12 is recommended for this project.

1. Clone or download this repository to your local machine in a separate folder.

2. Open the project using an IDE of your choice (VSCode recommended).

3. Open a terminal in your IDE (GitBash recommended for Windows).

4. Create a Python virtual environment:
   python -m venv cse6242

5. Activate the virtual environment:
   Windows (GitBash): source cse6242/Scripts/activate
   Windows (Command Prompt): cse6242\Scripts\activate.bat
   Windows (PowerShell): cse6242\Scripts\Activate.ps1
   Mac/Linux: source cse6242/bin/activate

6. Install required packages:
   pip install -r requirements.txt

7. Verify installation by checking that key packages are installed:
   - pandas, numpy, scikit-learn, xgboost for ML models
   - dash, plotly, polars for visualization
   - jupyter, ipykernel for notebook analysis

8. (Optional) For VSCode users: Install the Jupyter extension for an enhanced notebook experience.
   You can run notebooks via command line without this extension, but it provides better integration.

Note: When opening Jupyter notebooks, make sure to select the Python kernel from your virtual environment (cse6242).
In VSCode, click "Select Kernel" in the top-right corner and choose the cse6242 environment.
In Jupyter Notebook browser interface, select "Kernel" > "Change kernel" > "cse6242".


EXECUTION

To run the interactive web dashboard:

1. Ensure your virtual environment is activated:
   Windows (GitBash): source cse6242/Scripts/activate
   Windows (Command Prompt): cse6242\Scripts\activate.bat
   Windows (PowerShell): cse6242\Scripts\Activate.ps1
   Mac/Linux: source cse6242/bin/activate

2. Navigate to the visualization directory:
   cd visualization

3. Run the Dash application:
   python app.py

4. Open your web browser and navigate to:
   http://127.0.0.1:8050/

5. Use the dashboard controls to:
   - Select states from the dropdown menu
   - Filter by price range and minimum bedrooms using sliders
   - Explore multiple tabs for different visualizations (scatter plots, bar charts, correlations, trends, model insights)

To run the XGBoost model training:

1. Navigate to the xgboost_model directory:
   cd xgboost_model

2. Open and run the Jupyter notebook:
   jupyter notebook xgboost_analysis.ipynb

3. To view the XGBoost decision tree visualization:
   Open xgboost_tree.html in your web browser
   This file contains an interactive visualization of the trained tree structure

To explore alternative models (Decision Tree, Linear Regression):

1. Navigate to the alternative_models directory:
   cd alternative_models

2. Open the desired notebook in Jupyter:
   jupyter notebook decision_tree.ipynb
   jupyter notebook linear_regression.ipynb

To run the data cleaning pipeline:

1. Navigate to the data_cleaning directory:
   cd data_cleaning

2. Open and run the Jupyter notebook:
   jupyter notebook data-cleaning.ipynb
