import os

VIS_ROOT = os.path.dirname(os.path.dirname(__file__))  

PROJECT_ROOT = os.path.dirname(VIS_ROOT)

DATA_CLEANING_DIR = os.path.join(PROJECT_ROOT, "data_cleaning", "data")
DATA_ZIP_PATH = os.path.join(PROJECT_ROOT, "data_cleaning", "Data.zip")

CLEANED_PATH = os.path.join(DATA_CLEANING_DIR, "final_clean_data.csv")

MODEL_JSON_PATH = os.path.join(PROJECT_ROOT, "xgboost_model", "model_results.json")

STATE_PPS_PATH = os.path.join(DATA_CLEANING_DIR, "median_price_per_sqft_by_state.csv")
CITY_PPS_PATH  = os.path.join(DATA_CLEANING_DIR, "median_price_per_sqft_by_city.csv")
ZIP_PPS_PATH   = os.path.join(DATA_CLEANING_DIR, "median_price_per_sqft_by_zip.csv")