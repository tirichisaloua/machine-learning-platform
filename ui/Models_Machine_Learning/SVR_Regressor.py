"""
Support Vector Regression
Specialized module for SVR regression with proper feature scaling
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time


def train_svr(X_train, y_train, X_test, y_test, kernel='rbf', C=100.0, epsilon=0.01):
    """
    Train Support Vector Regressor
    
    Parameters:
    -----------
    X_train : array-like
        Training features (will be scaled internally)
    y_train : array-like
        Training target values
    X_test : array-like
        Test features
    y_test : array-like
        Test target values
    kernel : str
        Kernel type ('rbf', 'linear', 'poly', 'sigmoid')
    C : float
        Regularization parameter
    epsilon : float
        Tolerance band for errors
    
    Returns:
    --------
    dict : Model and evaluation metrics
    """
    print(f"\nSupport Vector Regressor - Kernel: {kernel}")
    
    start_time = time.time()
    
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    
    model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma='scale')
    model.fit(X_train_scaled, y_train)
    
    
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    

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
        'scaler': scaler,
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
        'training_time': training_time
    }
