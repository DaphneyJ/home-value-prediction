# Housing Data Dashboard

## Overview
This repository houses a Shiny-based interactive application for visualizing and analyzing housing data gathered from Kaggle's [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset/data). The interactive UI allows users to play with the data. Basic metrics, like median and count, and a state-level breakdown of the data is included. When loading the environment, please be patient as it might take a few minutes to fully render. Occasionally, the page will freeze when loading, this can simply be ignored by clicking on `Wait`.

## Prerequisites
- Python 3.12.9 or above
- Basic knowledge of terminal commands

## Setup Instructions
1. **Pull Appropriate Branch**:
   ```bash
   git checkout <branch-name>
   git pull origin <branch-name>
   cd HousingData
   ```

2. **Create a Virtual Environment** (recommended for dependency isolation):
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the App
To start the Shiny app, run the following command:
```bash
shiny run --reload app.py
```

The `--reload` flag ensures that the app reloads automatically whenever you make changes to the code.

## Notes
- Ensure you have Python 3.12.9 installed to avoid compatibility issues.
- Use the virtual environment to keep dependencies isolated from your global Python environment. (Optional)
- There are 4 sections in the code:
    1. Reading Data
    2. Formatting Data
    3. Utility Functions
    4. Visualizations

## Data Pre-processing
- The zipped CSV file is loaded into the environment as a Pandas data frame.
- The `brokered_by` column is dropped because it is irrelevant to our purpose.
- The `prev_sold_date` column is dropped because it contains plenty of NULL values and is irrelevant to our purpose.
- The `street` column is dropped because it is encoded and no supporting documentation can be found on how to decode.
- Non-US states are filtered out.
- District of Columbia is kept.
- Rows still containing NULL values are dropped
- Column data types are assigned as `housing_data = housing_data.astype({'price': float,'bed': int,'bath': float,'acre_lot': float,'house_size': int})`
- Zip codes are filled, so `100` becomes `00100`.

## Potential Advancements for the Future
- This is a skeleton code that is intended to be used for the CSE-6242 Project for the Fall 2025 semester.
- Object-oriented code where applicable
- Re-organiation of code allocation &rarr; Utility Functions moved to `utils.py`
- Advanced analytics &rarr; Machine Learning Algorhitms, Complex Statistical Modeling, etc.