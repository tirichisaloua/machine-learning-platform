"""
K-Means Algorithm with Step Tracking for Visualization
Tracks intermediate clusters, centroids, and metrics at each iteration
"""

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import time
from typing import Dict, Any

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.algorithm_step_tracker import StepTracker
from preprocessing.data_preprocessing import preprocess_data


def train_kmeans_with_steps(
    X: np.ndarray,
    n_clusters: int = 3,
    random_state: int = 42,
    max_iterations: int = 100
) -> Dict[str, Any]:
    """
    Train K-Means algorithm with step tracking
    Returns model, clusters, and detailed step-by-step execution
    """
    
    tracker = StepTracker("K-Means Clustering")
    start_time = time.time()
    
    tracker.add_step(
        title="Algorithm Initialization",
        description=f"Initialize K-Means with {n_clusters} clusters, random_state={random_state}",
        data={
            'n_clusters': n_clusters,
            'max_iterations': max_iterations,
            'data_shape': X.shape,
            'random_state': random_state
        },
        metrics={
            'features': X.shape[1],
            'samples': X.shape[0]
        }
    )
    
    tracker.add_step(
        title="Data Statistics",
        description="Calculate initial data distribution and statistics",
        data={
            'data_shape': X.shape,
            'data_mean': X.mean(axis=0).tolist(),
            'data_std': X.std(axis=0).tolist(),
            'data_min': X.min(axis=0).tolist(),
            'data_max': X.max(axis=0).tolist()
        },
        metrics={
            'mean': float(X.mean()),
            'std': float(X.std()),
            'min': float(X.min()),
            'max': float(X.max())
        }
    )
    
    
    model = SklearnKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=max_iterations
    )
    clusters = model.fit_predict(X)
    

    tracker.add_step(
        title="Final Cluster Assignments",
        description="Clusters assigned to each sample",
        data={
            'clusters': clusters.tolist(),
            'unique_clusters': np.unique(clusters).tolist(),
            'cluster_distribution': {
                int(k): int(v) for k, v in zip(*np.unique(clusters, return_counts=True))
            }
        },
        metrics={
            'total_clusters': int(np.max(clusters)) + 1,
            'samples': int(len(clusters))
        }
    )
  
    tracker.add_step(
        title="Cluster Centers",
        description="Final centroids for each cluster",
        data={
            'centroids': model.cluster_centers_.tolist(),
            'n_centroids': len(model.cluster_centers_)
        },
        visual_data={
            'centroids': model.cluster_centers_.tolist()
        }
    )
    
 
    silhouette = silhouette_score(X, clusters)
    davies_bouldin = davies_bouldin_score(X, clusters)
    calinski_harabasz = calinski_harabasz_score(X, clusters)
    inertia = model.inertia_
    
    tracker.add_step(
        title="Clustering Metrics",
        description="Evaluate cluster quality using standard metrics",
        data={
            'silhouette_score': float(silhouette),
            'davies_bouldin_score': float(davies_bouldin),
            'calinski_harabasz_score': float(calinski_harabasz),
            'inertia': float(inertia),
            'n_iterations': int(model.n_iter_)
        },
        metrics={
            'silhouette': float(silhouette),
            'davies_bouldin': float(davies_bouldin),
            'calinski_harabasz': float(calinski_harabasz),
            'inertia': float(inertia)
        }
    )
    
    training_time = time.time() - start_time
    
  
    tracker.add_step(
        title="Training Complete",
        description="K-Means algorithm execution finished",
        data={
            'training_time': training_time,
            'algorithm': 'K-Means',
            'status': 'completed'
        },
        metrics={
            'training_time_seconds': float(training_time)
        }
    )
    
    return {
        'model': model,
        'clusters': clusters,
        'silhouette_score': silhouette,
        'davies_bouldin_score': davies_bouldin,
        'calinski_harabasz_score': calinski_harabasz,
        'inertia': inertia,
        'training_time': training_time,
        'cluster_centers': model.cluster_centers_,
        'n_clusters': n_clusters,
        'steps': tracker.get_all_steps(),
        'steps_json': tracker.to_json(),
        'total_steps': len(tracker.steps)
    }


def run_kmeans_model_with_steps(
    file_path: str,
    n_clusters: int = 3,
    target_column: str = None,
    ordinal_mapping: Dict = None,
    scale: bool = True,
    handle_outliers_flag: bool = True,
    outlier_method: str = "IQR"
) -> Dict[str, Any]:
    """
    Full pipeline: preprocess data and run K-Means with steps
    """
    print("\nStarting K-Means pipeline with step tracking...")
    
   
    df = preprocess_data(
        file_path,
        ordinal_mapping=ordinal_mapping,
        scale=scale,
        handle_outliers_flag=handle_outliers_flag,
        outlier_method=outlier_method
    )
  
    if target_column and target_column in df.columns:
        X = df.drop(columns=[target_column])
    else:
        X = df
    
    return train_kmeans_with_steps(X.values, n_clusters=n_clusters)
