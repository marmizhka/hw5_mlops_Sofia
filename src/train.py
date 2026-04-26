import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import yaml
import os
from sklearn.datasets import make_regression

def load_params(params_path="params.yaml"):
    with open(params_path) as f:
        return yaml.safe_load(f)

def train_model():
    params = load_params()
    max_depth = params['model_params']['max_depth']
    random_state = params['model_params']['random_state']
    
    X, y = make_regression(n_features=4, n_informative=2, random_state=random_state, shuffle=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("HW5_Experiment")

    with mlflow.start_run():
        model = RandomForestRegressor(max_depth=max_depth, random_state=random_state)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("mse", mse)
        mlflow.sklearn.log_model(model, "model")
        print(f"Model trained. MSE: {mse}")

if __name__ == "__main__":
    train_model()
