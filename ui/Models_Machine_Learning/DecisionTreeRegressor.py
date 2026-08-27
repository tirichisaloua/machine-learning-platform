"""
Decision Tree Regressor
Specialized module for Decision Tree regression
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time


def train_decision_tree_regressor(X_train, y_train, X_test, y_test, max_depth=None, min_samples_split=2):
    """
    Train Decision Tree Regressor
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target values
    X_test : array-like
        Test features
    y_test : array-like
        Test target values
    max_depth : int or None
        Maximum depth of tree (None = unlimited)
    min_samples_split : int
        Minimum samples required to split a node
    
    Returns:
    --------
    dict : Model and evaluation metrics
    """
    print(f"\nDecision Tree Regressor - max_depth={max_depth}")
    
    start_time = time.time()
    
    
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    mse_train = mean_squared_error(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    
    training_time = time.time() - start_time
    
    print(f"MSE (Train) : {mse_train:.6f}")
    print(f"MSE (Test)  : {mse_test:.6f}")
    print(f"RMSE (Test) : {np.sqrt(mse_test):.6f}")
    print(f"MAE (Train) : {mae_train:.6f}")
    print(f"MAE (Test)  : {mae_test:.6f}")
    print(f"R² (Train)  : {r2_train:.6f}")
    print(f"R² (Test)   : {r2_test:.6f}")
    print(f"Training time : {training_time:.2f}s")
    
    return {
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'mse_train': mse_train,
        'mse_test': mse_test,
        'mae_train': mae_train,
        'mae_test': mae_test,
        'r2_train': r2_train,
        'r2_test': r2_test,
        'rmse_train': np.sqrt(mse_train),
        'rmse_test': np.sqrt(mse_test),
        'training_time': training_time,
        'feature_importances': model.feature_importances_
    }
