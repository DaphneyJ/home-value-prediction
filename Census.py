import requests
import pandas as pd

# Census API base
url = "https://api.census.gov/data/2020/acs/acs5"

# Variables: B01003_001E = Total population
params = {
    "get": "B01003_001E",
    "for": "zip code tabulation area:*"
}

# Make request
response = requests.get(url, params=params)
data = response.json()

# Convert to DataFrame
df = pd.DataFrame(data[1:], columns=data[0])
df.rename(columns={"B01003_001E": "population", "zip code tabulation area": "zip"}, inplace=True)

# Convert population to integer
df["population"] = df["population"].astype(int)

df.to_csv('zip_population.csv')