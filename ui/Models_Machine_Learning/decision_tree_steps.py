"""
Decision Tree Algorithm with Step Tracking for Visualization
Tracks tree depth, feature importance, and split information at each step
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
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


def train_decision_tree_with_steps(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    problem_type: str,
    max_depth: int = 5
) -> Dict[str, Any]:
    """
    Train Decision Tree algorithm with step tracking
    Returns model, predictions, and detailed step-by-step execution
    """
    
    tracker = StepTracker("Decision Tree")
    start_time = time.time()
    
    
    tracker.add_step(
        title="Algorithm Initialization",
        description=f"Initialize Decision Tree with max_depth={max_depth}, Problem Type: {problem_type}",
        data={
            'max_depth': max_depth,
            'problem_type': problem_type,
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
        },
        metrics={
            'training_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'features': X_train.shape[1],
            'max_depth': max_depth
        }
    )
    
   
    tracker.add_step(
        title="Training Data Analysis",
        description="Analyze feature distributions and target variable",
        data={
            'train_shape': X_train.shape,
            'feature_means': X_train.mean(axis=0).tolist()[:5],
            'feature_stds': X_train.std(axis=0).tolist()[:5],
            'target_distribution': {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
        },
        metrics={
            'mean': float(X_train.mean()),
            'std': float(X_train.std()),
            'unique_targets': len(np.unique(y_train))
        }
    )
    
    if problem_type == "classification":
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    else:
        model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    
    model.fit(X_train, y_train)
    
    tracker.add_step(
        title="Tree Construction Complete",
        description=f"Decision Tree built with max_depth={max_depth}",
        data={
            'actual_tree_depth': int(model.get_depth()),
            'total_nodes': int(model.tree_.node_count),
            'leaf_nodes': int(np.sum(model.tree_.children_left == -1)),
            'features_used': int(model.n_features_in_)
        },
        metrics={
            'tree_depth': int(model.get_depth()),
            'nodes': int(model.tree_.node_count),
            'leaves': int(np.sum(model.tree_.children_left == -1))
        }
    )
    
    
    feature_importance = model.feature_importances_
    top_features_idx = np.argsort(feature_importance)[-3:][::-1]
    
    tracker.add_step(
        title="Feature Importance Analysis",
        description="Identify most important features for splits",
        data={
            'feature_importance': feature_importance.tolist(),
            'top_features': [int(idx) for idx in top_features_idx],
            'top_importances': [float(feature_importance[idx]) for idx in top_features_idx]
        },
        metrics={
            'max_importance': float(np.max(feature_importance)),
            'min_importance': float(np.min(feature_importance)),
            'important_features': int(np.sum(feature_importance > 0.05))
        }
    )
  
    y_pred_train = model.predict(X_train)
    
    if problem_type == "classification":
        train_metric = accuracy_score(y_train, y_pred_train)
        metric_name = "accuracy"
    else:
        train_metric = r2_score(y_train, y_pred_train)
        metric_name = "r2_score"
    
    tracker.add_step(
        title="Training Set Evaluation",
        description="Evaluate model performance on training data",
        data={
            'predictions_count': len(y_pred_train),
            f'{metric_name}_train': float(train_metric),
            'mse_train': float(mean_squared_error(y_train, y_pred_train))
        },
        metrics={
            metric_name: float(train_metric),
            'mse': float(mean_squared_error(y_train, y_pred_train))
        }
    )
    
    
    y_pred_test = model.predict(X_test)
    
    if problem_type == "classification":
        test_metric = accuracy_score(y_test, y_pred_test)
    else:
        test_metric = r2_score(y_test, y_pred_test)
    
    tracker.add_step(
        title="Test Set Evaluation",
        description="Evaluate model performance on test data",
        data={
            'predictions_count': len(y_pred_test),
            f'{metric_name}_test': float(test_metric),
            'mse_test': float(mean_squared_error(y_test, y_pred_test))
        },
        metrics={
            metric_name: float(test_metric),
            'mse': float(mean_squared_error(y_test, y_pred_test))
        }
    )
    
    training_time = time.time() - start_time
    
    
    tracker.add_step(
        title="Training Complete",
        description="Decision Tree algorithm execution finished",
        data={
            'training_time': training_time,
            'algorithm': 'Decision Tree',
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
        'feature_importance': feature_importance,
        'training_time': training_time,
        'problem_type': problem_type,
        'steps': tracker.get_all_steps(),
        'steps_json': tracker.to_json(),
        'total_steps': len(tracker.steps)
    }


def run_decision_tree_model_with_steps(
    file_path: str,
    max_depth: int = 5,
    target_column: str = None,
    ordinal_mapping: Dict = None,
    scale: bool = True,
    handle_outliers_flag: bool = True,
    outlier_method: str = "IQR"
) -> Dict[str, Any]:
    """
    Full pipeline: preprocess data and run Decision Tree with steps
    """
    print("\nStarting Decision Tree pipeline with step tracking...")
 
    df = preprocess_data(
        file_path,
        ordinal_mapping=ordinal_mapping,
        scale=scale,
        handle_outliers_flag=handle_outliers_flag,
        outlier_method=outlier_method
    )
    
   
    if target_column and target_column in df.columns:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        raise ValueError(f"Target column '{target_column}' not found in dataset")
    
    
    problem_type = detect_problem_type(y)
    
   
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return train_decision_tree_with_steps(
        X_train.values, y_train.values, X_test.values, y_test.values,
        problem_type=problem_type,
        max_depth=max_depth
    )
