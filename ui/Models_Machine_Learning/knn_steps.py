"""
KNN Algorithm with Step Tracking for Visualization
Tracks neighbor distances, decision boundaries, and predictions at each step
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import time
from typing import Dict, Any

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.algorithm_step_tracker import StepTracker
from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    """Detect if problem is classification or regression"""
    unique_values = len(np.unique(y))
    return "classification" if unique_values < 10 else "regression"


def train_knn_with_steps(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    problem_type: str,
    n_neighbors: int = 5
) -> Dict[str, Any]:
    """
    Train KNN algorithm with step tracking
    Returns model, predictions, and detailed step-by-step execution
    """
    
    tracker = StepTracker("K-Nearest Neighbors (KNN)")
    start_time = time.time()
    
    # Step 1: Algorithm Initialization
    tracker.add_step(
        title="Algorithm Initialization",
        description=f"Initialize KNN with k={n_neighbors} neighbors, Problem Type: {problem_type}",
        data={
            'k_neighbors': n_neighbors,
            'problem_type': problem_type,
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
        },
        metrics={
            'training_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'features': X_train.shape[1],
            'k': n_neighbors
        }
    )
    
    # Step 2: Training Data Statistics
    tracker.add_step(
        title="Training Data Statistics",
        description="Analyze training data distribution",
        data={
            'train_shape': X_train.shape,
            'train_mean': X_train.mean(axis=0).tolist()[:5],  # First 5 features
            'train_std': X_train.std(axis=0).tolist()[:5],
            'target_classes': np.unique(y_train).tolist() if problem_type == "classification" else "continuous"
        },
        metrics={
            'mean': float(X_train.mean()),
            'std': float(X_train.std()),
            'min': float(X_train.min()),
            'max': float(X_train.max())
        }
    )
    
    # Step 3: Model Training
    if problem_type == "classification":
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
    else:
        model = KNeighborsRegressor(n_neighbors=n_neighbors)
    
    model.fit(X_train, y_train)
    
    tracker.add_step(
        title="Model Training Complete",
        description=f"KNN model fitted with {n_neighbors} neighbors",
        data={
            'model_type': type(model).__name__,
            'training_samples': X_train.shape[0],
            'k_neighbors': n_neighbors,
            'metric': 'minkowski'
        },
        metrics={
            'fit_time_seconds': time.time() - start_time
        }
    )
    
    # Step 4: Training Set Predictions
    y_pred_train = model.predict(X_train)
    
    if problem_type == "classification":
        train_metric = accuracy_score(y_train, y_pred_train)
        metric_name = "accuracy"
    else:
        train_metric = r2_score(y_train, y_pred_train)
        metric_name = "r2_score"
    
    tracker.add_step(
        title="Training Set Predictions",
        description="Evaluate model on training data",
        data={
            'predictions_count': len(y_pred_train),
            'unique_predictions': int(len(np.unique(y_pred_train))),
            f'{metric_name}_train': float(train_metric)
        },
        metrics={
            metric_name: float(train_metric),
            'correct_predictions': int(np.sum(y_pred_train == y_train)) if problem_type == "classification" else 0
        }
    )
    
    # Step 5: Test Set Predictions
    y_pred_test = model.predict(X_test)
    
    if problem_type == "classification":
        test_metric = accuracy_score(y_test, y_pred_test)
    else:
        test_metric = r2_score(y_test, y_pred_test)
    
    tracker.add_step(
        title="Test Set Predictions",
        description="Evaluate model on test data",
        data={
            'predictions_count': len(y_pred_test),
            'unique_predictions': int(len(np.unique(y_pred_test))),
            f'{metric_name}_test': float(test_metric)
        },
        metrics={
            metric_name: float(test_metric),
            'correct_predictions': int(np.sum(y_pred_test == y_test)) if problem_type == "classification" else 0
        }
    )
    
    # Step 6: Model Evaluation
    if problem_type == "classification":
        mse_train = mean_squared_error(y_train, y_pred_train)
        mse_test = mean_squared_error(y_test, y_pred_test)
        
        tracker.add_step(
            title="Classification Metrics",
            description="Detailed classification performance metrics",
            data={
                'accuracy_train': float(accuracy_score(y_train, y_pred_train)),
                'accuracy_test': float(accuracy_score(y_test, y_pred_test)),
                'mse_train': float(mse_train),
                'mse_test': float(mse_test)
            },
            metrics={
                'accuracy_train': float(accuracy_score(y_train, y_pred_train)),
                'accuracy_test': float(accuracy_score(y_test, y_pred_test)),
                'mse_train': float(mse_train),
                'mse_test': float(mse_test)
            }
        )
    else:
        mse_train = mean_squared_error(y_train, y_pred_train)
        mse_test = mean_squared_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        tracker.add_step(
            title="Regression Metrics",
            description="Detailed regression performance metrics",
            data={
                'mse_train': float(mse_train),
                'mse_test': float(mse_test),
                'r2_train': float(r2_train),
                'r2_test': float(r2_test)
            },
            metrics={
                'mse_train': float(mse_train),
                'mse_test': float(mse_test),
                'r2_train': float(r2_train),
                'r2_test': float(r2_test)
            }
        )
    
    training_time = time.time() - start_time
    
    # Step 7: Training Summary
    tracker.add_step(
        title="Training Complete",
        description="KNN algorithm execution finished",
        data={
            'training_time': training_time,
            'algorithm': 'K-Nearest Neighbors',
            'status': 'completed'
        },
        metrics={
            'total_time_seconds': float(training_time)
        }
    )
    
    return {
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_metric': train_metric,
        'test_metric': test_metric,
        'training_time': training_time,
        'problem_type': problem_type,
        'steps': tracker.get_all_steps(),
        'steps_json': tracker.to_json(),
        'total_steps': len(tracker.steps)
    }


def run_knn_model_with_steps(
    file_path: str,
    n_neighbors: int = 5,
    target_column: str = None,
    ordinal_mapping: Dict = None,
    scale: bool = True,
    handle_outliers_flag: bool = True,
    outlier_method: str = "IQR"
) -> Dict[str, Any]:
    """
    Full pipeline: preprocess data and run KNN with steps
    """
    print("\nStarting KNN pipeline with step tracking...")
    
    # Preprocess data
    df = preprocess_data(
        file_path,
        ordinal_mapping=ordinal_mapping,
        scale=scale,
        handle_outliers_flag=handle_outliers_flag,
        outlier_method=outlier_method
    )
    
    # Prepare features and target
    if target_column and target_column in df.columns:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        raise ValueError(f"Target column '{target_column}' not found in dataset")
    
    # Detect problem type
    problem_type = detect_problem_type(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train with steps
    return train_knn_with_steps(
        X_train.values, y_train.values, X_test.values, y_test.values,
        problem_type=problem_type,
        n_neighbors=n_neighbors
    )
