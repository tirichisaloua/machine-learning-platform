"""
Multi-Layer Perceptron (Neural Network) Regressor
Specialized module for MLP regression with adaptive learning
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time


def train_mlp_regressor(X_train, y_train, X_test, y_test, hidden_layer_sizes=(100, 50), max_iter=1000):
    """
    Train Multi-Layer Perceptron Regressor
    
    Parameters:
    -----------
    X_train : array-like
        Training features (should be scaled)
    y_train : array-like
        Training target values
    X_test : array-like
        Test features
    y_test : array-like
        Test target values
    hidden_layer_sizes : tuple
        Number of neurons in each hidden layer
    max_iter : int
        Maximum number of iterations
    
    Returns:
    --------
    dict : Model and evaluation metrics
    """
    print(f"\nMLP Regressor - Architecture: {hidden_layer_sizes}")
    
    start_time = time.time()
    
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        alpha=0.0001,
        tol=1e-6,
        n_iter_no_change=50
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
    print(f"Iterations: {model.n_iter_}")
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
        'n_iter': model.n_iter_,
        'loss_curve': model.loss_curve_ if hasattr(model, 'loss_curve_') else None
    }
