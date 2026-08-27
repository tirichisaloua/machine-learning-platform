"""
Regression Model Visualizations
Comprehensive visualization functions for regression evaluation and analysis
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import base64
from io import BytesIO
import json


def fig_to_base64(fig):
    """Convert matplotlib figure to base64 encoded string"""
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close(fig)
    return image_base64


def plot_actual_vs_predicted(y_true, y_pred, model_name="Model"):
    """
    Plot actual vs predicted values with perfect prediction line
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Values', fontsize=11, fontweight='bold')
    ax.set_ylabel('Predicted Values', fontsize=11, fontweight='bold')
    ax.set_title(f'Actual vs Predicted - {model_name}', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig_to_base64(fig)


def plot_residuals(y_true, y_pred, model_name="Model"):
    """
    Plot residuals scatter plot
    """
    residuals = y_true - y_pred
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.axhline(y=residuals.std(), color='orange', linestyle=':', lw=1, alpha=0.5, label='±1 Std Dev')
    ax.axhline(y=-residuals.std(), color='orange', linestyle=':', lw=1, alpha=0.5)
    
    ax.set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    ax.set_ylabel('Residuals', fontsize=11, fontweight='bold')
    ax.set_title(f'Residuals Plot - {model_name}', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig_to_base64(fig)


def plot_residuals_distribution(y_true, y_pred, model_name="Model"):
    """
    Plot histogram and KDE of residuals
    """
    residuals = y_true - y_pred
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.histplot(residuals, kde=True, bins=30, ax=ax, stat='density', edgecolor='k')
    ax.axvline(x=0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Residuals', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title(f'Distribution of Residuals - {model_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    return fig_to_base64(fig)


def plot_prediction_error_distribution(y_true, y_pred, model_name="Model"):
    """
    Plot absolute prediction errors
    """
    errors = np.abs(y_true - y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.histplot(errors, kde=True, bins=30, ax=ax, stat='density', color='steelblue', edgecolor='k')
    ax.set_xlabel('Absolute Prediction Error', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title(f'Absolute Prediction Error Distribution - {model_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    return fig_to_base64(fig)


def generate_regression_visualizations(y_true_test, y_pred_test, y_true_train=None, y_pred_train=None, model_name="Regression Model"):
    """
    Generate all regression visualizations as base64 encoded images
    """
    visualizations = {}
    
    try:
        visualizations['actual_vs_predicted'] = plot_actual_vs_predicted(y_true_test, y_pred_test, model_name)
    except Exception as e:
        print(f"Error generating actual vs predicted plot: {e}")
    
    try:
        visualizations['residuals'] = plot_residuals(y_true_test, y_pred_test, model_name)
    except Exception as e:
        print(f"Error generating residuals plot: {e}")
    
    try:
        visualizations['residuals_distribution'] = plot_residuals_distribution(y_true_test, y_pred_test, model_name)
    except Exception as e:
        print(f"Error generating residuals distribution plot: {e}")
    
    try:
        visualizations['error_distribution'] = plot_prediction_error_distribution(y_true_test, y_pred_test, model_name)
    except Exception as e:
        print(f"Error generating error distribution plot: {e}")
    
    return visualizations
