"""
Clustering Model Factory
Specialized factory for clustering tasks with unsupervised validation
"""

import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


class ClusteringFactory:
    """
    Factory for training clustering models
    Uses unsupervised metrics only (no ground truth required)
    """
    
    MODELS = {'kmeans', 'dbscan', 'hierarchical'}
    
    @staticmethod
    def evaluate(X_test, y_pred, inertia=None):
        """
        Unsupervised evaluation for clustering
        Never uses ground truth labels
        Returns all 4 key clustering metrics
        """
        if len(np.unique(y_pred)) < 2:
            return {
                'silhouette_score': 0.0,
                'n_clusters': 1,
                'davies_bouldin': float('inf'),
                'calinski_harabasz': 0.0,
                'inertia': float('inf') if inertia is None else inertia
            }
        
        metrics = {
            'silhouette_score': float(silhouette_score(X_test, y_pred)),
            'n_clusters': int(len(np.unique(y_pred))),
            'calinski_harabasz': float(calinski_harabasz_score(X_test, y_pred))
        }
        
        try:
            metrics['davies_bouldin'] = float(davies_bouldin_score(X_test, y_pred))
        except:
            pass
        
        if inertia is not None:
            metrics['inertia'] = float(inertia)
        
        return metrics
    
    @staticmethod
    def validate_cluster_count(X, max_k=10):
        """
        Determine optimal number of clusters using elbow method
        Returns silhouette scores for different k values
        """
        from sklearn.cluster import KMeans
        
        silhouette_scores = []
        
        for k in range(2, min(max_k + 1, len(X))):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                score = silhouette_score(X, labels)
                silhouette_scores.append({'k': k, 'silhouette': score})
            except:
                continue
        
        return silhouette_scores
