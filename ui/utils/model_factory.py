"""
Model Factory for Machine Learning Algorithms
Integrates Models_Machine_Learning folder algorithms with clean train/evaluate interfaces
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, r2_score, mean_absolute_error,
    silhouette_score, adjusted_rand_score
)

# Add Models_Machine_Learning to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Models_Machine_Learning'))

# Import model training functions from Models_Machine_Learning
from Decision_Tree import train_decision_tree
from KNN import train_knn
from Random_Forest import train_random_forest
from SVM import train_svm_kernels
from Naive_Bayes import train_naive_bayes
from Neural_Network import train_neural_network
from kmeans import train_kmeans


class ModelFactory:
    """
    Factory class to create and train ML models from Models_Machine_Learning folder.
    Provides a clean, unified interface for all algorithms.
    """
    
    # Model registry mapping model names to their training functions
    MODEL_REGISTRY = {
        # Classification models
        'decision_tree': {
            'train_func': train_decision_tree,
            'supports': ['classification', 'regression'],
            'default_params': {'max_depth': None, 'min_samples_split': 2}
        },
        'random_forest': {
            'train_func': train_random_forest,
            'supports': ['classification', 'regression'],
            'default_params': {'n_estimators': 100}
        },
        'knn': {
            'train_func': train_knn,
            'supports': ['classification', 'regression'],
            'default_params': {'n_neighbors': 5}
        },
        'svm': {
            'train_func': train_svm_kernels,
            'supports': ['classification', 'regression'],
            'default_params': {'kernels': ['rbf']}
        },
        'naive_bayes': {
            'train_func': train_naive_bayes,
            'supports': ['classification'],
            'default_params': {}
        },
        'neural_network': {
            'train_func': train_neural_network,
            'supports': ['classification', 'regression'],
            'default_params': {'hidden_layer_sizes': (100, 50), 'max_iter': 500}
        },
        # Regression models
        'linear_regression': {
            'train_func': None,  # Handled separately
            'supports': ['regression'],
            'default_params': {}
        },
        # Clustering models
        'kmeans': {
            'train_func': train_kmeans,
            'supports': ['clustering'],
            'default_params': {'n_clusters': 3}
        }
    }
    
    @staticmethod
    def detect_problem_type(y):
        """
        Automatically detect if problem is classification or regression.
        
        Parameters:
        -----------
        y : pandas.Series or numpy.array
            Target variable
            
        Returns:
        --------
        str : 'classification' or 'regression'
        """
        if isinstance(y, pd.Series):
            unique_values = y.nunique()
        else:
            unique_values = len(np.unique(y))
        
        # Heuristic: less than 10 unique values = classification
        if unique_values < 10:
            return "classification"
        else:
            return "regression"
    
    @staticmethod
    def train_model(X, y, model_name, problem_type=None, test_size=0.2, **kwargs):
        """
        Train a model using the factory pattern.
        
        Parameters:
        -----------
        X : pandas.DataFrame or numpy.array
            Features
        y : pandas.Series or numpy.array
            Target variable
        model_name : str
            Name of the model to train
        problem_type : str, optional
            Type of problem ('classification', 'regression', 'clustering')
            If None, will be auto-detected
        test_size : float
            Proportion of dataset for testing (default: 0.2)
        **kwargs : dict
            Additional parameters for specific models
            
        Returns:
        --------
        dict : Training results with metrics and model
        """
        # Convert to numpy if needed
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        # Auto-detect problem type if not provided
        if problem_type is None:
            problem_type = ModelFactory.detect_problem_type(y)
        
        # Validate model name
        if model_name not in ModelFactory.MODEL_REGISTRY:
            raise ValueError(f"Model '{model_name}' not found in registry. "
                           f"Available models: {list(ModelFactory.MODEL_REGISTRY.keys())}")
        
        model_info = ModelFactory.MODEL_REGISTRY[model_name]
        
        # Validate problem type compatibility
        if problem_type not in model_info['supports']:
            raise ValueError(f"Model '{model_name}' does not support '{problem_type}'. "
                           f"Supported types: {model_info['supports']}")
        
        # Handle clustering separately (no train/test split)
        if problem_type == 'clustering':
            return ModelFactory._train_clustering(X, y, model_name, **kwargs)
        
        # Split data for classification/regression
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Train the model
        if model_name == 'linear_regression':
            return ModelFactory._train_linear_regression(
                X_train, X_test, y_train, y_test, **kwargs
            )
        else:
            return ModelFactory._train_standard_model(
                X_train, X_test, y_train, y_test, 
                model_name, problem_type, **kwargs
            )
    
    @staticmethod
    def _train_standard_model(X_train, X_test, y_train, y_test, 
                              model_name, problem_type, **kwargs):
        """Train standard models (non-linear regression)"""
        model_info = ModelFactory.MODEL_REGISTRY[model_name]
        train_func = model_info['train_func']
        default_params = model_info['default_params'].copy()
        default_params.update(kwargs)
        
        # Call the training function from Models_Machine_Learning
        result = train_func(X_train, y_train, X_test, y_test, problem_type, **default_params)
        
        # Standardize the output format
        standardized = ModelFactory._standardize_results(result, problem_type, model_name)
        
        # Add y_test and y_train for visualization
        standardized['y_test'] = y_test
        standardized['y_train'] = y_train
        
        return standardized
    
    @staticmethod
    def _train_linear_regression(X_train, X_test, y_train, y_test, **kwargs):
        """Train linear regression model (not in Models_Machine_Learning, use sklearn)"""
        from sklearn.linear_model import LinearRegression
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        result = {
            'model': model,
            'train_mse': mean_squared_error(y_train, y_pred_train),
            'test_mse': mean_squared_error(y_test, y_pred_test),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'r2_train': r2_score(y_train, y_pred_train),
            'r2_test': r2_score(y_test, y_pred_test),
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test
        }
        
        standardized = ModelFactory._standardize_results(result, 'regression', 'linear_regression')
        
        # Add y_test and y_train for visualization
        standardized['y_test'] = y_test
        standardized['y_train'] = y_train
        
        return standardized
    
    @staticmethod
    def _train_clustering(X, y, model_name, **kwargs):
        """Train clustering models"""
        model_info = ModelFactory.MODEL_REGISTRY[model_name]
        train_func = model_info['train_func']
        default_params = model_info['default_params'].copy()
        default_params.update(kwargs)
        
        # For clustering, we don't use y for training, but may use it for evaluation
        result = train_func(X, **default_params)
        
        # Standardize clustering results
        standardized = {
            'model': result['model'],
            'model_name': model_name,
            'problem_type': 'clustering',
            'metrics': {
                'silhouette_score': result.get('silhouette_score', None),
                'n_clusters': result.get('n_clusters', None),
                'inertia': result.get('inertia', None)
            },
            'y_pred': result.get('clusters', None),
            'training_time': result.get('training_time', None)
        }
        
        # Add adjusted_rand_score if y is provided
        if y is not None and 'clusters' in result:
            standardized['metrics']['adjusted_rand_score'] = adjusted_rand_score(
                y, result['clusters']
            )
        
        return standardized
    
    @staticmethod
    def _standardize_results(result, problem_type, model_name):
        """
        Standardize results from different models to a common format.
        
        Parameters:
        -----------
        result : dict
            Raw results from model training function
        problem_type : str
            Type of problem ('classification' or 'regression')
        model_name : str
            Name of the model
            
        Returns:
        --------
        dict : Standardized results
        """
        standardized = {
            'model': result.get('model'),
            'model_name': model_name,
            'problem_type': problem_type,
            'metrics': {},
            'y_test': None,
            'y_pred': None,
            'y_train': None,
            'y_pred_train': None
        }
        
        if problem_type == 'classification':
            # Extract classification metrics
            standardized['metrics'] = {
                'accuracy': result.get('test_accuracy') or result.get('test_metric'),
                'train_accuracy': result.get('train_accuracy') or result.get('train_metric'),
                'f1_score': result.get('f1_score'),
                'precision': result.get('precision'),
                'recall': result.get('recall')
            }
            
            # Handle SVM special case (returns list of results)
            if model_name == 'svm' and isinstance(result, list):
                # Get best result from SVM kernels
                best_result = max(result, key=lambda x: x.get('test_metric', 0))
                standardized['model'] = best_result.get('model')
                standardized['metrics']['accuracy'] = best_result.get('test_metric')
                standardized['metrics']['train_accuracy'] = best_result.get('train_metric')
                standardized['y_pred'] = best_result.get('y_pred_test')
                standardized['y_pred_train'] = best_result.get('y_pred_train')
            else:
                standardized['y_pred'] = result.get('y_pred_test') or result.get('y_pred')
                standardized['y_pred_train'] = result.get('y_pred_train')
                
        elif problem_type == 'regression':
            # Extract regression metrics
            standardized['metrics'] = {
                'rmse': np.sqrt(result.get('test_mse') or result.get('test_metric', 0)),
                'mae': result.get('test_mae') or result.get('test_metric'),
                'r2_score': result.get('r2_test') or result.get('r2_test'),
                'train_r2': result.get('r2_train') or result.get('r2_train')
            }
            
            # Handle SVM special case
            if model_name == 'svm' and isinstance(result, list):
                best_result = min(result, key=lambda x: x.get('test_metric', float('inf')))
                standardized['model'] = best_result.get('model')
                standardized['metrics']['rmse'] = np.sqrt(best_result.get('test_metric', 0))
                standardized['metrics']['r2_score'] = best_result.get('r2_test')
                standardized['y_pred'] = best_result.get('y_pred_test')
                standardized['y_pred_train'] = best_result.get('y_pred_train')
            else:
                standardized['y_pred'] = result.get('y_pred_test') or result.get('y_pred')
                standardized['y_pred_train'] = result.get('y_pred_train')
        
        # Add training time if available
        if 'training_time' in result:
            standardized['training_time'] = result['training_time']
        
        return standardized
    
    @staticmethod
    def get_available_models(problem_type=None):
        """
        Get list of available models, optionally filtered by problem type.
        
        Parameters:
        -----------
        problem_type : str, optional
            Filter by problem type ('classification', 'regression', 'clustering')
            
        Returns:
        --------
        list : List of available model names
        """
        if problem_type:
            return [
                name for name, info in ModelFactory.MODEL_REGISTRY.items()
                if problem_type in info['supports']
            ]
        return list(ModelFactory.MODEL_REGISTRY.keys())
    
    @staticmethod
    def evaluate_model(model, X_test, y_test, problem_type):
        """
        Evaluate a trained model on test data.
        
        Parameters:
        -----------
        model : trained model object
            The trained model to evaluate
        X_test : numpy.array
            Test features
        y_test : numpy.array
            Test target
        problem_type : str
            Type of problem ('classification', 'regression', 'clustering')
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        if problem_type == 'classification':
            return {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred, average='weighted'),
                'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0)
            }
        elif problem_type == 'regression':
            return {
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'mae': mean_absolute_error(y_test, y_pred),
                'r2_score': r2_score(y_test, y_pred)
            }
        else:  # clustering
            return {
                'silhouette_score': silhouette_score(X_test, y_pred)
            }
