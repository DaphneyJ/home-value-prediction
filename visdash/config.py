import os
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CLEANED_PATH = os.path.join(DATA_DIR, "cleaned_data_short.csv")
HOUSING_PATH = os.path.join(DATA_DIR, "housing_data_short.csv")
MODEL_JSON_PATH = os.path.join(DATA_DIR, "model_results.json")