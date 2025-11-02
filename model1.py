import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error, r2_score


class DataPipeline:
    def __init__(self, data_path="HousingData/final_clean_data.zip"): 
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.stats = None
        self.model = None
        self.model_type = None
        self.best_parameters = None
        self.residuals = None
        self.y_pred = None
        
    def load_data(self, use_sample=False):
        self.df = pd.read_csv(self.data_path, compression='zip')  
        print("Data Shape:", self.df.shape)
        print("Column Names:", list(self.df.columns))
        print("\nData Types\n:", self.df.dtypes)
        print("\nFirst few rows:")
        display(self.df.head())
        
        if use_sample:
            self.df = self.df.sample(5000)
            print("\nSample df Shape:", self.df.shape)
        return self.df
    
    def prepare_data(self, target='price'):
        df = self.df.dropna()
        columns_to_drop = [target, 'city', 'state', 'Unnamed: 0']
        print("Dropped features:", columns_to_drop)

        X = df.drop(columns=columns_to_drop).copy() 
        y = df[target].copy()
            
        numerical_cols = X.select_dtypes(include='number').columns.to_list()
        categorical_cols = X.select_dtypes(exclude='number').columns.to_list()
        
        # Scale numerical
        if numerical_cols:
            scaler = StandardScaler()
            X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
            
        # OHE categorical
        if categorical_cols:
            X = pd.get_dummies(X, columns=categorical_cols)
        return X, y
    
    def split_data(self, X, y, split=0.8, random_state=1):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, train_size=split, random_state=random_state)
        print("Training Split:", split)
        print("Train size:", len(self.X_train), "Test size:", len(self.X_test))
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def save_data(self):
        self.X_train.to_csv("processed_data_X_train.csv", index=False)
        self.X_test.to_csv("processed_data_X_test.csv", index=False)
        self.y_train.to_csv("processed_data_y_train.csv", index=False, header=['price'])
        self.y_test.to_csv("processed_data_y_test.csv", index=False, header=['price'])
        print("Processed data saved")
        
    def log_stats(self):
        self.stats = pd.DataFrame({
            'metric': ['original_rows', 'original_cols', 'train_size', 'test_size', 
                       'num_features', 'target_mean', 'target_std'],
            'value': [self.df.shape[0], self.df.shape[1], len(self.X_train), len(self.X_test), 
                      self.X_train.shape[1], self.y_train.mean(), self.y_train.std()]})
        display(self.stats)
        return self.stats
    
    def fit_model(self, model_type='gradient_boost', tune_params=False):
        print("Training", model_type)
        
        # RF
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                                n_estimators=50,          
                                max_depth=15,  
                                max_features='sqrt', 
                                n_jobs=-1,
                                random_state=1
            ).fit(self.X_train, self.y_train)  
            
        # GBR    
        elif model_type == 'gradient_boost':
            self.model = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    random_state=1
            ).fit(self.X_train, self.y_train)

        # XGBoost 
        elif model_type == 'xgboost':
            if tune_params:
                print("xboost parameter tuning...")
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1],
                    'max_depth': [3, 6, 9],
                    'subsample': [0.7, 1.0],
                    'colsample_bytree': [0.7, 1.0],
                    'gamma': [0, 0.1],
                }
                
                grid_search = GridSearchCV(
                    estimator=xgb.XGBRegressor(objective='reg:squarederror', 
                                               tree_method='hist', random_state=23),
                    param_grid=param_grid,
                    scoring='neg_root_mean_squared_error',
                    cv=5,
                    n_jobs=-1,
                    verbose=1)
                
                grid_search.fit(self.X_train, self.y_train)
                print(f"\nBest parameters: {grid_search.best_params_}")
                print(f"Best CV RMSE: {np.sqrt(-grid_search.best_score_):.2f}")
                self.best_parameters = grid_search.best_estimator_
                self.model = grid_search.best_estimator_
            else:
                self.model = xgb.XGBRegressor(
                    objective='reg:squarederror',
                    tree_method='hist',
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=23
                ).fit(self.X_train, self.y_train)
                
        # elif model_type == 'xgboost':
        #     if tune_params:
        #         self.model = self.train_xgboost_tuned()
        #     else:
        #         self.model = self.train_xgboost_default()
                
        elif model_type == 'linear':
            self.model = LinearRegression().fit(self.X_train, self.y_train)
        else:
            raise ValueError("Invalid model type")

        self.model_type = model_type
        y_pred = self.model.predict(self.X_test)
        self.y_pred = y_pred
        
        self.residuals = self.y_test.values - y_pred
        self._evaluate_model(y_pred)
        return y_pred
        
    
    def _evaluate_model(self, y_pred):
        mse = mean_squared_error(self.y_test, y_pred)
        rmse = root_mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)

        print(f"\n{self.model_type.upper()} Results:")
        print("MSE:", mse, "\nRMSE:", rmse, "\nMAE:", mae)
        print("R2:", r2)
        
        self.last_metrics = {'rmse': rmse, 'mae': mae,'r2': r2, 
                             'mse': mse, 'model_type': self.model_type}
        
    def get_feature_importance(self, top_n=10):
        if not hasattr(self.model, 'feature_importances_'):
            print(f"{self.model_type} feature importance not suported")
            return None
        
        feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        print(f"\nTop {top_n} Features ({self.model_type}):")
        print(feature_importance.to_string(index=False))    
        return feature_importance
    
    def run_pipeline(self, use_sample=False, model_type='random_forest', tune_params=False, save_output=False):
        self.load_data(use_sample=use_sample)
        X, y = self.prepare_data()
        self.split_data(X, y)
        self.log_stats()
        if save_output:
            self.save_data()
        
        predictions = self.fit_model(model_type=model_type, tune_params=tune_params)
        self.get_feature_importance()
        return self.stats, self.X_train, self.X_test, self.y_train, self.y_test


if __name__ == "__main__":
    pipeline = DataPipeline()
    stats, X_train, X_test, y_train, y_test = pipeline.run_pipeline(use_sample=True,  model_type='random_forest', tune_params=False, save_output=False)
    
    