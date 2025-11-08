import pandas as pd
import numpy as np
import xgboost as xgb
import zipfile
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    root_mean_squared_error, 
    r2_score, 
    mean_absolute_error
)
from sklearn.model_selection import GridSearchCV

class HousingPriceXGBoostModel:
    def __init__(self):
        self.model: xgb.XGBRegressor
        self.X: pd.DataFrame
        self.y: pd.Series
        self.categorical_features: list = []
        self.test_size = 0.2
        self.random_state = 23
        self.parameters = {
            'objective': 'reg:squarederror',
            'tree_method': 'hist',
            'eval_metric': "rmse",
            'nthread': 2
        }
        self.param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 6, 9],
            'subsample': [0.7, 1.0],
            'colsample_bytree': [0.7, 1.0],
            'gamma': [0, 0.1],
        }

    def extract_features_and_target(self, df: pd.DataFrame, target_column: str):
        self.X = df.drop(
            target_column, 
            axis=1
            )
        self.y = df[target_column]
        return self.X, self.y

    def convert_categoricals(self, categorical_columns: list):
        self.categorical_features = categorical_columns
        for col in categorical_columns:
            self.X[col] = self.X[col].astype('category')

    def split_data(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, 
            self.y, 
            test_size=self.test_size,
            random_state=self.random_state
        )
        return X_train, X_test, y_train, y_test

    def create_regression_matrices(self, X_train, X_test, y_train, y_test):
        dtrain = xgb.DMatrix(
            X_train, 
            y_train, 
            enable_categorical=True
            )
        dtest = xgb.DMatrix(
            X_test, 
            y_test, 
            enable_categorical=True
            )
        return dtrain, dtest

    def train(self, X_train, y_train):
        self.model = xgb.XGBRegressor(**self.parameters, enable_categorical=True)
        self.model.fit(
            X_train, 
            y_train
            )
        return self.model

    def prediction(self, X):
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        if hasattr(self, 'best_parameters') and self.best_parameters is not None:
            return self.best_parameters.predict(X)
        return self.model.predict(X)

    def evaluate(self, y_real, y_pred):
        rmse = root_mean_squared_error(
            y_real, 
            y_pred
            )
        r2 = r2_score(
            y_real, 
            y_pred
            )
        mae = mean_absolute_error(
            y_real,
            y_pred
        )
        print(f"RMSE: {rmse:.2f}")
        print(f"R2 Score: {r2:.2f}")
        print(f"MAE: {mae:.2f}")
        self.rmse = rmse
        self.r2 = r2
        self.mae = mae
        self.n_samples = len(y_real)
        self.residuals = y_real - y_pred
        return True

    def hyperparameter_tuning(self, X, y, param_grid, cache_path="best_params.json"):
        if os.path.exists(cache_path):
            print(f"Loading cached parameters from {cache_path}")
            with open(cache_path, 'r') as f:
                best_params = json.load(f)
            combined_params = {
                **self.parameters, 
                **best_params
                }
            self.best_parameters = xgb.XGBRegressor(
                **combined_params, 
                enable_categorical=True
                )
            print("Model created with cached parameters. Fitting model...")
            self.best_parameters.fit(X, y)
            print("Model fitted with cached parameters.")
            return
            
        grid_search = GridSearchCV(
            estimator=xgb.XGBRegressor(**self.parameters, enable_categorical=True),
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error',
            cv=5,
            verbose=1,
            n_jobs=7
        )
        grid_search.fit(X, y)
        self.best_parameters = grid_search.best_estimator_
        return
    
    def cache_best_parameters(self, save_path="best_params.json"):
        if os.path.exists(save_path):
            print(f"File {save_path} already exists. No need to cache best parameters.")
            return
        elif self.model is None:
            raise ValueError("Model has not been trained yet.")
        elif not hasattr(self, 'best_parameters'):
            raise ValueError("Hyperparameter tuning has not been performed yet.")
        else:
            best_params = {
                'n_estimators': self.best_parameters.get_params()['n_estimators'],
                'learning_rate': self.best_parameters.get_params()['learning_rate'],
                'max_depth': self.best_parameters.get_params()['max_depth'],
                'subsample': self.best_parameters.get_params()['subsample'],
                'colsample_bytree': self.best_parameters.get_params()['colsample_bytree'],
                'gamma': self.best_parameters.get_params()['gamma']
            }
            print(f"Best parameters: {best_params}")
            with open(save_path, 'w') as f:
                json.dump(best_params, f, indent=4)
            print(f"Best parameters saved to {save_path}")
            return

    def formulate_model_summary(self):
        if not hasattr(self, 'rmse') or not hasattr(self, 'r2') or not hasattr(self, 'mae') or not hasattr(self, 'n_samples'):
            raise ValueError("Model has not been evaluated yet.")
        
        summary = {
            "metrics": {
                "model": "XGBoost",
                "timestamp": pd.Timestamp.now().isoformat(),
                "r2": float(self.r2),
                "rmse": float(self.rmse),
                "mae": float(self.mae),
                "n_samples": int(self.n_samples),
                "train_test_split": {
                    "train_size": float(1 - self.test_size),
                    "test_size": float(self.test_size)
                }
            },
            "feature_importance": [],
            "residual_analysis": {
                "mean_error": float(np.mean(self.residuals)),
                "std_dev_error": float(np.std(self.residuals)),
                "max_error": float(np.max(np.abs(self.residuals))),
                "notes": "TBD"
            },
            "model_summary": {
                "library": f"xgboost=={xgb.__version__}",
                "target_variable": "price",
                "features_used": self.X.columns.tolist(),
                "feature_engineering_notes": [
                    "Removed extreme outliers above $2M.",
                    "Applied log-transform on price for stability.", ### THESE WILL NEED TO BE UPDATED BASED ON WHAT IS ACTUALLY DONE
                    "Scaled continuous variables using MinMaxScaler."
                ]
            }
        }

        shap_values = []
        for feature, importance, direction in zip(
            self.X.columns,
            self.model.feature_importances_,
            ["positive" if val > 0 else "negative" for val in self.model.feature_importances_]
        ):
            shap_values.append({
                "feature": feature,
                "mean_shap": float(importance),
                "direction": direction,
                "description": "TBD"
            })
        summary["feature_importance"] = shap_values
        self.summary = summary
        return

    def finalize_model(self, save_path="model_results.json"):
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        elif not hasattr(self, 'summary'):
            raise ValueError("Model summary has not been formulated yet.")
        with open(save_path, 'w') as f:
            json.dump(self.summary, f, indent=4)
        print(f"Model summary saved to {save_path}")
        return