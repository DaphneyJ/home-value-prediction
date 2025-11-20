Team 30 - Unbiased Housing Price Prediction

DESCRIPTION

This project's objectives are to improve transparency, fairness, and interpretability in US real estate price prediction. Traditional platforms such as Zillow's Zestimate
can often be biased on using proprietary models that lack transparency for data analysis in the housing market. This can lead to skepticism and promote historical bias towards
individuals and communities based on housing arrangements, especially in communicites that undergo complex inequity. This project aims to address issues in this area by providing 
an open, data-driven platform solution for housing interpretability and evaluation. 

This project utilized a dataset of over two million US housing records and fed it into a data pipeline that performs cleaning, cleansing, and feature engineered additions to be
trained on predictive machine learning models to provide weights used to evaluate which features most influence housing prices and trends in the market. 

The insights are displayed on an interactive web based dashboard that visualizes market patterns, feature correlation, model performance, and more. Users can interact with the
dashboard to explore trends and predictions in the US real estate market and can be used to draw conclusions of bias in this field. 

INSTALLATION

Prerequisites: Python 3.11. Do NOT use higher - it will install packages but fail at runtime. 

1. Download the CODE folder to your local machine.

2. Open a terminal in the CODE directory.

3. Open a terminal in your IDE (GitBash recommended for Windows).

4. Create a Python virtual environment at the project's root directory:
   python -m venv cse6242

5. Activate the virtual environment:
   Windows (GitBash): source cse6242/Scripts/activate
   Windows (Command Prompt): cse6242\Scripts\activate.bat
   Windows (PowerShell): cse6242\Scripts\Activate.ps1
   Mac/Linux: source cse6242/bin/activate
   * Note that Virtualenv inherits the system Python by default. Users must create the environment explicitly with Python 3.11.

6. Upgrade Pip & Install required packages:
   pip install --upgrade pip
   pip install -r requirements.txt

7. (Optional) For VSCode users: Install the Jupyter extension for an enhanced notebook experience.
   You can run notebooks via command line without this extension, but it provides better integration.

Note: When opening Jupyter notebooks, ensure the “cse6242” environment is selected as the kernel.

EXECUTION

To run the interactive web dashboard:

2. Navigate to the visualization directory:
       cd visualization

3. Ensure package is installed in editable mode. Be sure that pip install -r requirements.txt has been ran prior:
       pip install -e .

4. Start the Dash application:
       python app.py

5. Open your web browser and go to:
       http://127.0.0.1:8050/

5. The displayed dashboard includes interactive components such as
- Scatter plots for price vs. home size
- Bar charts of median listing price by state
- Heatmaps of feature correlations
- Trend lines for price patterns
- Model Diagnostics and SHAP feature importance.
- Filters by state, price range, bedrooms, and more.

To run the XGBoost model training:

1. Navigate to the xgboost_model directory:
   cd xgboost_model

2. Open and run the Jupyter notebook (make sure the proper kernel is selected):
   jupyter notebook xgboost_analysis.ipynb

3. To view the XGBoost decision tree visualization:
   Open xgboost_tree.html in your web browser.

To explore alternative models (Decision Tree, Linear Regression):

1. Navigate to the alternative_models directory:
   cd alternative_models

2. Open and run the desired notebook in Jupyter (make sure the proper kernel is selected):
   jupyter notebook decision_tree.ipynb
   jupyter notebook linear_regression.ipynb

To run the data cleaning pipeline:

1. Navigate to the data_cleaning directory:
   cd data_cleaning

2. Open and run the Jupyter notebook (make sure the proper kernel is selected):
   jupyter notebook data-cleaning.ipynb
