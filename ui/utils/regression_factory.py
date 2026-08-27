"""
Regression Model Factory
Specialized factory for regression tasks with combined metrics
"""

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class RegressionFactory:
    """
    Factory for training regression models
    Uses combined R² + RMSE strategy for model comparison
    """
    
    MODELS = {
        'linear_regression', 'decision_tree', 'random_forest',
        'knn', 'svm', 'neural_network'
    }
    
    @staticmethod
    def evaluate(y_test, y_pred, y_train=None, y_pred_train=None):
        """
        Comprehensive regression evaluation with combined metrics
        Uses both R² and RMSE for better model comparison
        """
        mse_test = mean_squared_error(y_test, y_pred)
        mae_test = mean_absolute_error(y_test, y_pred)
        r2_test = r2_score(y_test, y_pred)
        
        metrics = {
            'r2_test': float(r2_test),
            'rmse_test': float(np.sqrt(mse_test)),
            'mae_test': float(mae_test)
        }
        
        if y_train is not None and y_pred_train is not None:
            mse_train = mean_squared_error(y_train, y_pred_train)
            mae_train = mean_absolute_error(y_train, y_pred_train)
            r2_train = r2_score(y_train, y_pred_train)
            
            metrics['r2_train'] = float(r2_train)
            metrics['rmse_train'] = float(np.sqrt(mse_train))
            metrics['mae_train'] = float(mae_train)
        
        return metrics
    
    @staticmethod
    def select_best_model(models_results):
        """
        Select best model using combined strategy: R² with RMSE validation
        Prevents selecting models with high variance
        """
        best_model = None
        best_score = float('-inf')
        
        for result in models_results:
            r2 = result['metrics'].get('r2_test', 0)
            rmse = result['metrics'].get('rmse_test', float('inf'))
            
            # Combined score: R² with penalty for high RMSE
            combined_score = r2 - (0.1 * rmse)
            
            if combined_score > best_score:
                best_score = combined_score
                best_model = result
        
        return best_model
