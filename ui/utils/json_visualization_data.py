"""
Module for converting model results to interactive visualization JSON data
Provides structured data for frontend Recharts visualizations
Eliminates static image generation - all data is JSON
"""

import numpy as np
import json
from typing import Dict, List, Any

class VisualizationDataGenerator:
    """
    Generates JSON data for interactive visualizations
    Used by frontend to render dynamic charts with Recharts
    """
    
    @staticmethod
    def generate_regression_data(results: Dict) -> Dict[str, Any]:
        """
        Generate JSON data for regression visualizations
        
        Returns:
        --------
        dict with keys:
            - actual_vs_predicted: scatter plot data
            - residuals: residuals plot data
            - residuals_distribution: histogram data
            - error_distribution: error analysis data
            - metrics_summary: regression metrics
        """
        try:
            y_test = results.get('y_test', [])
            y_pred = results.get('y_pred', [])
            
            # Handle case where data might be strings from JSON serialization
            if isinstance(y_test, (list, tuple)):
                y_test = np.array(y_test, dtype=float)
            elif not isinstance(y_test, np.ndarray):
                y_test = np.array([float(y_test)], dtype=float)
            else:
                y_test = np.array(y_test, dtype=float)
            
            if isinstance(y_pred, (list, tuple)):
                y_pred = np.array(y_pred, dtype=float)
            elif not isinstance(y_pred, np.ndarray):
                y_pred = np.array([float(y_pred)], dtype=float)
            else:
                y_pred = np.array(y_pred, dtype=float)
            
            # Get metrics - handle both dict and non-dict formats
            metrics = results.get('metrics', {})
            if not isinstance(metrics, dict):
                metrics = {}
            
            # Calculate residuals safely
            if len(y_test) > 0 and len(y_pred) > 0:
                residuals = y_test - y_pred
                absolute_errors = np.abs(residuals)
            else:
                residuals = np.array([])
                absolute_errors = np.array([])
            
            return {
                'actual_vs_predicted': VisualizationDataGenerator._create_scatter_data(
                    y_test, y_pred, 'Actual', 'Predicted'
                ),
                'residuals': VisualizationDataGenerator._create_residuals_data(
                    y_pred, residuals
                ),
                'residuals_distribution': VisualizationDataGenerator._create_histogram_data(
                    residuals, 'Residuals', 20
                ),
                'error_distribution': VisualizationDataGenerator._create_histogram_data(
                    absolute_errors, 'Absolute Error', 20
                ),
                'metrics_summary': {
                    'r2_score': float(metrics.get('r2_test', 0)) if metrics.get('r2_test') is not None else 0.0,
                    'rmse': float(metrics.get('rmse_test', 0)) if metrics.get('rmse_test') is not None else 0.0,
                    'mae': float(metrics.get('mae_test', 0)) if metrics.get('mae_test') is not None else 0.0,
                    'metrics': [
                        {'name': 'R² Score', 'value': float(metrics.get('r2_test', 0)) if metrics.get('r2_test') is not None else 0.0},
                        {'name': 'RMSE', 'value': float(metrics.get('rmse_test', 0)) if metrics.get('rmse_test') is not None else 0.0},
                        {'name': 'MAE', 'value': float(metrics.get('mae_test', 0)) if metrics.get('mae_test') is not None else 0.0}
                    ]
                }
            }
        except Exception as e:
            print(f"[VISUALIZATION] Error generating regression data: {str(e)}")
            return {
                'actual_vs_predicted': [],
                'residuals': [],
                'residuals_distribution': [],
                'error_distribution': [],
                'metrics_summary': {
                    'r2_score': 0.0,
                    'rmse': 0.0,
                    'mae': 0.0,
                    'metrics': []
                }
            }
    
    @staticmethod
    def generate_classification_data(results: Dict) -> Dict[str, Any]:
        """
        Generate JSON data for classification visualizations
        
        Returns:
        --------
        dict with keys:
            - confusion_matrix: heatmap data
            - class_distribution: bar chart data
            - metrics_summary: classification metrics
        """
        try:
            y_test = results.get('y_test', [])
            y_pred = results.get('y_pred', [])
            
            if isinstance(y_test, (list, tuple)):
                y_test = np.array(y_test)
            else:
                y_test = np.array([y_test])
            
            if isinstance(y_pred, (list, tuple)):
                y_pred = np.array(y_pred)
            else:
                y_pred = np.array([y_pred])
            
            metrics = results.get('metrics', {})
            if not isinstance(metrics, dict):
                metrics = {}
            
            # Safely compute confusion matrix
            try:
                from sklearn.metrics import confusion_matrix as sklearn_cm
                cm = sklearn_cm(y_test, y_pred)
            except:
                # Fallback: create empty confusion matrix
                cm = np.array([[0]])
            
            return {
                'confusion_matrix': VisualizationDataGenerator._create_confusion_matrix_data(cm),
                'class_distribution': VisualizationDataGenerator._create_class_distribution_data(
                    y_test, y_pred
                ),
                'metrics_summary': {
                    'accuracy': float(metrics.get('accuracy_test', 0)) if metrics.get('accuracy_test') is not None else 0.0,
                    'f1_score': float(metrics.get('f1_weighted', 0)) if metrics.get('f1_weighted') is not None else 0.0,
                    'metrics': [
                        {'name': 'Accuracy', 'value': float(metrics.get('accuracy_test', 0)) if metrics.get('accuracy_test') is not None else 0.0},
                        {'name': 'F1-Score', 'value': float(metrics.get('f1_weighted', 0)) if metrics.get('f1_weighted') is not None else 0.0}
                    ]
                }
            }
        except Exception as e:
            print(f"[VISUALIZATION] Error generating classification data: {str(e)}")
            return {
                'confusion_matrix': {'matrix': [], 'classes': [], 'heatmap': []},
                'class_distribution': [],
                'metrics_summary': {
                    'accuracy': 0.0,
                    'f1_score': 0.0,
                    'metrics': []
                }
            }
    
    @staticmethod
    def generate_clustering_data(results: Dict, X_test=None) -> Dict[str, Any]:
        """
        Generate JSON data for clustering visualizations
        
        Parameters:
        -----------
        results : dict
            Model training results including y_pred, metrics, centroids, etc.
            For clustering, also includes X_test (preprocessed feature data for visualization)
        X_test : array-like, optional
            Test features for visualization. If not provided, tries to get from results
        
        Returns:
        --------
        dict with keys:
            - cluster_scatter: scatter plot of 2D PCA-reduced data with cluster colors
            - centroids_plot: plot of cluster centers
            - elbow_method: elbow curve for k selection
            - cluster_sizes: bar chart of cluster sizes
            - cluster_validation: validation metrics across k values
            - metrics_summary: clustering metrics
        """
        try:
            n_clusters = results.get('n_clusters', None)
            print(f"[VISUALIZATION] 🎯 generate_clustering_data - Retrieved n_clusters from results: {n_clusters}")
            
            y_pred = results.get('y_pred', [])
            cluster_validation = results.get('cluster_validation', [])
            metrics = results.get('metrics', {})
            
            cluster_scatter_data = []
            centroids_data = []
            elbow_data = []
            
            X_test_vis = results.get('X_test_vis', None)
            if X_test_vis is None:
                X_test_vis = results.get('X_test', None)
                print(f"[VISUALIZATION] 📥 X_test_vis not found, using raw X_test")
            else:
                print(f"[VISUALIZATION] ✅ Using pre-fitted PCA data from training")
            
            # Convert to numpy array if it's a list (from JSON serialization)
            if X_test_vis is not None:
                if isinstance(X_test_vis, list):
                    X_test_vis = np.array(X_test_vis, dtype=float)
                    print(f"[VISUALIZATION] ✅ Converted X_test_vis from list to numpy array - shape: {X_test_vis.shape}")
            
            # Handle y_pred conversion
            if isinstance(y_pred, (list, tuple)):
                y_pred = np.array(y_pred)
            elif not isinstance(y_pred, np.ndarray):
                y_pred = np.array([y_pred])
            else:
                y_pred = np.array(y_pred)
            
            print(f"[VISUALIZATION] 🔵 Clustering visualization - X_test_vis shape: {X_test_vis.shape if X_test_vis is not None else None}, y_pred shape: {y_pred.shape}")
            print(f"[VISUALIZATION] 📊 Using n_clusters={n_clusters} from results for visualization")
            
            if X_test_vis is not None and len(X_test_vis) > 0:
                print(f"[VISUALIZATION] ✅ Using pre-fitted PCA visualization data")
                X_vis = X_test_vis if X_test_vis.shape[1] >= 2 else X_test_vis
                
                # Create scatter plot data
                cluster_scatter_data = VisualizationDataGenerator._create_cluster_scatter_data(
                    X_vis, y_pred
                )
                print(f"[VISUALIZATION] ✅ Scatter plot created - {len(cluster_scatter_data)} points")
                
                # Create centroids plot if available
                centroids = results.get('centroids', None)
                if centroids is not None:
                    centroids = np.array(centroids)
                    pca_components = results.get('pca_components', None)
                    pca_mean = results.get('pca_mean', None)
                    
                    if pca_components is not None and pca_mean is not None:
                        pca_components = np.array(pca_components)
                        pca_mean = np.array(pca_mean)
                        # Transform centroids using the same PCA: (X - mean) @ components.T
                        centroids_centered = centroids - pca_mean
                        # Project onto the first 2 principal components
                        centroids_vis = centroids_centered @ pca_components[:2].T
                        print(f"[VISUALIZATION] ✅ Centroids transformed using training PCA - shape: {centroids_vis.shape}")
                    else:
                        # Fallback: if PCA data not available, just use first 2 features of centroids
                        centroids_vis = centroids[:, :2] if centroids.shape[1] >= 2 else centroids
                        print(f"[VISUALIZATION] ⚠️ Using fallback centroids visualization (raw features)")
                    
                    centroids_data = VisualizationDataGenerator._create_centroids_plot_data(
                        centroids_vis, y_pred
                    )
                    print(f"[VISUALIZATION] ✅ Centroids plot created - {len(centroids_data)} points")
            else:
                print(f"[VISUALIZATION] ⚠️ X_test_vis is None or empty - skipping scatter and centroids plots")
            
            if cluster_validation:
                elbow_data = VisualizationDataGenerator._create_elbow_method_data(
                    cluster_validation
                )
                print(f"[VISUALIZATION] ✅ Elbow method data created - {len(elbow_data)} points")
            else:
                inertia = results.get('inertia', None)
                if inertia is not None and n_clusters is not None:
                    elbow_data = [{
                        'k': int(n_clusters),
                        'inertia': float(inertia)
                    }]
                    print(f"[VISUALIZATION] ✅ Elbow method fallback data created with n_clusters={n_clusters}")
                elif inertia is not None:
                    # Fallback: count unique clusters from predictions
                    unique_clusters = len(np.unique(y_pred))
                    elbow_data = [{
                        'k': unique_clusters,
                        'inertia': float(inertia)
                    }]
                    print(f"[VISUALIZATION] ⚠️ Elbow method created from y_pred unique clusters: {unique_clusters}")
            
            unique_clusters, counts = np.unique(y_pred, return_counts=True)
            
            n_clusters_for_summary = n_clusters if n_clusters is not None else len(unique_clusters)
            
            return {
                'cluster_scatter': cluster_scatter_data,
                'centroids_plot': centroids_data,
                'elbow_method': elbow_data,
                'cluster_sizes': VisualizationDataGenerator._create_cluster_sizes_data(
                    unique_clusters, counts
                ),
                'cluster_validation': VisualizationDataGenerator._create_cluster_validation_data(
                    cluster_validation
                ),
                'metrics_summary': {
                    'silhouette_score': float(metrics.get('silhouette_score', 0)) if metrics.get('silhouette_score') is not None else 0.0,
                    'n_clusters': int(n_clusters_for_summary),
                    'metrics': [
                        {'name': 'Silhouette Score', 'value': float(metrics.get('silhouette_score', 0)) if metrics.get('silhouette_score') is not None else 0.0},
                        {'name': 'Number of Clusters', 'value': int(n_clusters_for_summary)}
                    ]
                }
            }
        except Exception as e:
            print(f"[VISUALIZATION] ❌ Error generating clustering data: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'cluster_scatter': [],
                'centroids_plot': [],
                'elbow_method': [],
                'cluster_sizes': [],
                'cluster_validation': [],
                'metrics_summary': {
                    'silhouette_score': 0.0,
                    'n_clusters': 0,
                    'metrics': []
                }
            }
    
    # ============================================================================
    # Helper methods for data transformation
    # ============================================================================
    
    @staticmethod
    def _create_scatter_data(x_values, y_values, x_label='X', y_label='Y') -> List[Dict]:
        """Transform scatter plot data"""
        data = []
        for x, y in zip(x_values, y_values):
            data.append({
                x_label: float(x),
                y_label: float(y)
            })
        return data
    
    @staticmethod
    def _create_residuals_data(y_pred, residuals) -> List[Dict]:
        """Transform residuals plot data"""
        data = []
        for pred, resid in zip(y_pred, residuals):
            data.append({
                'Predicted': float(pred),
                'Residual': float(resid)
            })
        return data
    
    @staticmethod
    def _create_histogram_data(values, label, bins=20) -> List[Dict]:
        """Transform histogram data using numpy binning"""
        hist, bin_edges = np.histogram(values, bins=bins)
        data = []
        for i in range(len(hist)):
            bin_center = (bin_edges[i] + bin_edges[i+1]) / 2
            data.append({
                'bin': f'{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}',
                'count': int(hist[i]),
                label: float(bin_center)
            })
        return data
    
    @staticmethod
    def _create_confusion_matrix_data(cm) -> Dict[str, Any]:
        """Transform confusion matrix to JSON"""
        n_classes = cm.shape[0]
        data = {
            'matrix': cm.tolist(),
            'classes': [f'Class {i}' for i in range(n_classes)],
            'heatmap': []
        }
        
        for i in range(n_classes):
            for j in range(n_classes):
                data['heatmap'].append({
                    'x': f'Pred {j}',
                    'y': f'True {i}',
                    'value': int(cm[i, j])
                })
        
        return data
    
    @staticmethod
    def _create_class_distribution_data(y_test, y_pred) -> List[Dict]:
        """Compare true vs predicted class distribution"""
        unique_classes = sorted(set(y_test) | set(y_pred))
        data = []
        
        for cls in unique_classes:
            true_count = np.sum(y_test == cls)
            pred_count = np.sum(y_pred == cls)
            
            data.append({
                'class': f'Class {cls}',
                'actual': int(true_count),
                'predicted': int(pred_count)
            })
        
        return data
    
    @staticmethod
    def _create_cluster_sizes_data(clusters, counts) -> List[Dict]:
        """Transform cluster sizes to bar chart data"""
        data = []
        for cluster_id, count in zip(clusters, counts):
            data.append({
                'cluster': f'Cluster {int(cluster_id)}',
                'size': int(count)
            })
        return data
    
    @staticmethod
    def _create_cluster_validation_data(cluster_validation) -> List[Dict]:
        """Transform cluster validation curve data"""
        return [
            {
                'k': item.get('k', 0),
                'silhouette': float(item.get('silhouette', 0))
            }
            for item in cluster_validation
        ]
    
    @staticmethod
    def _create_cluster_scatter_data(X_2d, labels) -> List[Dict]:
        """Transform 2D PCA data and cluster labels to scatter plot data"""
        data = []
        for point, label in zip(X_2d, labels):
            data.append({
                'x': float(point[0]),
                'y': float(point[1]),
                'cluster': int(label)
            })
        return data
    
    @staticmethod
    def _create_centroids_plot_data(centroids_2d, all_labels) -> List[Dict]:
        """Transform centroids (already 2D) to plot data"""
        data = []
        for i, centroid in enumerate(centroids_2d):
            data.append({
                'x': float(centroid[0]),
                'y': float(centroid[1]),
                'cluster': i,
                'size': int(np.sum(all_labels == i))  # Size proportional to cluster size
            })
        return data
    
    @staticmethod
    def _create_elbow_method_data(cluster_validation) -> List[Dict]:
        """Transform elbow method curve data (k vs inertia or k vs silhouette)"""
        data = []
        for item in cluster_validation:
            # Support both 'inertia' and 'silhouette' keys
            if isinstance(item, dict):
                k = item.get('k', 0)
                inertia = item.get('inertia', None)
                silhouette = item.get('silhouette', None)
                
                entry = {'k': int(k)}
                if inertia is not None:
                    entry['inertia'] = float(inertia)
                if silhouette is not None:
                    entry['silhouette'] = float(silhouette)
                
                if entry:  # Only add if we have data
                    data.append(entry)
        return data
