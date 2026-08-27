"""
Clustering-specific visualization utilities
Generates 2D cluster scatter plots using PCA for high-dimensional data
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from io import BytesIO
import base64

class ClusteringVisualizer:
    """Generate visualizations for clustering results"""
    
    @staticmethod
    def create_cluster_scatter(X_data, labels, centroids=None):
        """
        Create 2D scatter plot of clusters using PCA if needed
        
        Parameters:
        -----------
        X_data : array-like
            Feature matrix for visualization
        labels : array-like
            Cluster assignments
        centroids : array-like, optional
            Cluster centroids
        
        Returns:
        --------
        str : Base64 encoded PNG image, or None if error
        """
        try:
            X_data = np.array(X_data)
            labels = np.array(labels)
            
            # If more than 2 dimensions, use PCA
            if X_data.shape[1] > 2:
                pca = PCA(n_components=2)
                X_plot = pca.fit_transform(X_data)
                if centroids is not None:
                    centroids = pca.transform(np.array(centroids))
            else:
                X_plot = X_data
            
            # Create figure with dark theme
            fig, ax = plt.subplots(figsize=(10, 8))
            fig.patch.set_facecolor('#1e293b')
            ax.set_facecolor('#1e293b')
            
            # Plot clusters with distinct colors
            unique_labels = np.unique(labels)
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for label, color in zip(unique_labels, colors):
                mask = labels == label
                ax.scatter(X_plot[mask, 0], X_plot[mask, 1],
                          c=[color], label=f'Cluster {int(label)}',
                          s=80, alpha=0.7, edgecolors='#334155', linewidth=1)
            
            # Plot centroids if provided
            if centroids is not None:
                ax.scatter(centroids[:, 0], centroids[:, 1],
                          c='red', marker='X', s=300, 
                          edgecolors='white', linewidth=2,
                          label='Centroids', zorder=5)
            
            ax.set_xlabel('Component 1', fontsize=12, color='#cbd5e1')
            ax.set_ylabel('Component 2', fontsize=12, color='#cbd5e1')
            ax.set_title('Cluster Distribution (PCA-reduced)', 
                        fontsize=14, fontweight='bold', pad=20, color='#f1f5f9')
            ax.legend(loc='best', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
            ax.grid(True, alpha=0.3, color='#334155')
            
            # Style axes
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#334155')
            ax.spines['bottom'].set_color('#334155')
            
            plt.tight_layout()
            
            # Convert to base64
            img_buffer = BytesIO()
            fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close(fig)
            
            return img_base64
        except Exception as e:
            print(f"[CLUSTERING] Error creating cluster scatter: {e}")
            import traceback
            traceback.print_exc()
            return None
