"""
Classification Model Factory
Specialized factory for classification tasks with balanced metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)


class ClassificationFactory:
    """
    Factory for training classification models
    Handles class imbalance and provides task-specific metrics
    """
    
    MODELS = {
        'logistic_regression', 'decision_tree', 'random_forest',
        'knn', 'svm', 'naive_bayes', 'neural_network'
    }
    
    @staticmethod
    def evaluate(y_test, y_pred, y_train=None, y_pred_train=None):
        """
        Comprehensive classification evaluation with only essential metrics
        
        Returns only 4 metrics on test set as per best practices:
        - Accuracy: Overall correctness
        - Precision: True positives out of predicted positives
        - Recall: True positives out of actual positives
        - F1-Score: Harmonic mean (use weighted for imbalanced classes)
        
        NO training metrics to avoid optimistic bias
        """
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1_score': float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        }
        
        # Add confusion matrix data for visualization
        try:
            cm = confusion_matrix(y_test, y_pred)
            metrics['confusion_matrix'] = cm.tolist()
        except:
            pass
        
        return metrics
    
    @staticmethod
    def is_imbalanced(y, threshold=0.7):
        """Check if classes are imbalanced"""
        unique, counts = np.unique(y, return_counts=True)
        ratios = counts / len(y)
        return bool(np.max(ratios) > threshold)
