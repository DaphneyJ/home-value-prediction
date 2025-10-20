import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('HousingData/realtor-data.zip.csv.zip', compression='zip')
df.head()

# Prepare data



# def load_data(data):
#     df = pd.read_csv('HousingData/realtor-data.zip.csv.zip', compression='zip')
#     return df

# def prepare_data(df, target='Price'):
#     X = df.drop(columns=target)
#     y = df[target]
    