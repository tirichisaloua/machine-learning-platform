"""
Module de visualisation des résultats
Génère des graphiques avec Matplotlib et Seaborn
Avec support pour task-specific rendering (classification, regression, clustering)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import base64
from io import BytesIO

# Configuration du style Power BI
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.facecolor'] = '#1e293b'
plt.rcParams['figure.facecolor'] = '#1e293b'
plt.rcParams['savefig.facecolor'] = '#1e293b'
plt.rcParams['text.color'] = '#f1f5f9'
plt.rcParams['axes.labelcolor'] = '#cbd5e1'
plt.rcParams['xtick.color'] = '#cbd5e1'
plt.rcParams['ytick.color'] = '#cbd5e1'
plt.rcParams['axes.edgecolor'] = '#334155'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.color'] = '#334155'


class Visualizer:
    """
    Classe pour créer des visualisations task-specific
    Génère des graphiques différents selon le type de problème
    """
    
    def __init__(self):
        pass
    
    def create_visualizations(self, results):
        """
        Crée toutes les visualisations selon le type de problème
        
        Parameters:
        -----------
        results : dict
            Résultats de l'entraînement avec métriques
        
        Returns:
        --------
        dict : Dictionnaire avec les images encodées en base64
        """
        problem_type = results.get('problem_type')
        viz_images = {}
        
        if problem_type == 'classification':
            viz_images = self._create_classification_viz(results)
        elif problem_type == 'regression':
            viz_images = self._create_regression_viz(results)
        elif problem_type == 'clustering':
            viz_images = self._create_clustering_viz(results)
        
        return viz_images
    
    def get_task_specific_explanation(self, results):
        """
        Generate task-specific explanation for results
        
        Parameters:
        -----------
        results : dict
            Results from model training
        
        Returns:
        --------
        dict : Explanation strings for each problem type
        """
        problem_type = results.get('problem_type')
        metrics = results.get('metrics', {})
        
        if problem_type == 'classification':
            return self._explain_classification_results(results, metrics)
        elif problem_type == 'regression':
            return self._explain_regression_results(results, metrics)
        elif problem_type == 'clustering':
            return self._explain_clustering_results(results, metrics)
        
        return {}
    
    def _explain_classification_results(self, results, metrics):
        """Generate classification-specific explanations"""
        accuracy = metrics.get('accuracy', 0)
        precision = metrics.get('precision', 0)
        recall = metrics.get('recall', 0)
        f1 = metrics.get('f1_score', 0)
        class_imbalance = results.get('class_imbalance', False)
        
        explanation = {
            'title': 'Classification Results',
            'primary_metric': f'Accuracy: {accuracy:.2%}',
            'interpretation': self._classify_accuracy(accuracy),
            'secondary_metric': f'F1-Score (Weighted): {f1:.2%}',
            'secondary_interpretation': 'Balanced metric accounting for class distribution',
            'warnings': []
        }
        
        if class_imbalance:
            explanation['warnings'].append(
                'Class imbalance detected - F1-Score is more reliable than Accuracy'
            )
        
        if f1 < accuracy - 0.1:
            explanation['warnings'].append(
                'F1-Score is significantly lower than Accuracy - Model may be biased towards majority class'
            )
        
        return explanation
    
    def _explain_regression_results(self, results, metrics):
        """Generate regression-specific explanations"""
        r2 = metrics.get('r2_test', 0)
        rmse = metrics.get('rmse_test', 0)
        
        explanation = {
            'title': 'Regression Results',
            'primary_metric': f'R² Score: {r2:.4f}',
            'interpretation': self._classify_r2(r2),
            'secondary_metric': f'RMSE: {rmse:.4f}',
            'secondary_interpretation': 'Lower RMSE indicates better fit',
            'warnings': []
        }
        
        if r2 < 0.5:
            explanation['warnings'].append(
                'Low R² score - Model may not capture relationship well. Consider feature engineering.'
            )
        
        return explanation
    
    def _explain_clustering_results(self, results, metrics):
        """Generate clustering-specific explanations"""
        silhouette = metrics.get('silhouette_score', 0)
        n_clusters = metrics.get('n_clusters', 0)
        cluster_validation = results.get('cluster_validation', [])
        
        explanation = {
            'title': 'Clustering Results',
            'primary_metric': f'Silhouette Score: {silhouette:.4f}',
            'interpretation': self._classify_silhouette(silhouette),
            'cluster_info': f'Number of clusters: {n_clusters}',
            'warnings': []
        }
        
        if silhouette < 0.3:
            explanation['warnings'].append(
                'Low silhouette score - Cluster separation is weak. Try adjusting number of clusters.'
            )
        
        if cluster_validation:
            best_k = max(cluster_validation, key=lambda x: x.get('silhouette', -1))
            if best_k.get('k') != n_clusters:
                explanation['warnings'].append(
                    f'Optimal k appears to be {best_k["k"]} based on silhouette score'
                )
        
        return explanation
    
    def _classify_accuracy(self, accuracy):
        """Classify accuracy level"""
        if accuracy >= 0.95:
            return 'Excellent - Very high accuracy'
        elif accuracy >= 0.85:
            return 'Good - Strong classification performance'
        elif accuracy >= 0.70:
            return 'Fair - Acceptable performance'
        else:
            return 'Poor - Consider model improvements'
    
    def _classify_r2(self, r2):
        """Classify R² score"""
        if r2 >= 0.9:
            return 'Excellent - Model explains 90%+ of variance'
        elif r2 >= 0.7:
            return 'Good - Model explains 70-90% of variance'
        elif r2 >= 0.5:
            return 'Fair - Model explains 50-70% of variance'
        else:
            return 'Poor - Model explains <50% of variance'
    
    def _classify_silhouette(self, silhouette):
        """Classify silhouette score"""
        if silhouette >= 0.7:
            return 'Excellent - Strong cluster separation'
        elif silhouette >= 0.5:
            return 'Good - Reasonable cluster separation'
        elif silhouette >= 0.25:
            return 'Fair - Weak cluster separation'
        else:
            return 'Poor - Clusters heavily overlap'
    
    def _create_classification_viz(self, results):
        """
        Create classification visualizations for supervised classification tasks
        Includes confusion matrix, metrics comparison, and class distribution
        """
        images = {}
        
        # 1. Matrice de confusion
        try:
            from sklearn.metrics import confusion_matrix
            y_test = np.array(results['y_test'])
            y_pred = np.array(results['y_pred'])
            
            cm = confusion_matrix(y_test, y_pred)
            images['confusion_matrix'] = self._plot_confusion_matrix(cm)
        except Exception as e:
            print(f"Erreur matrice de confusion : {e}")
        
        # 2. Comparaison des métriques (Accuracy, F1, Precision, Recall)
        metrics = results.get('metrics', {})
        if metrics:
            images['metrics_comparison'] = self._plot_metrics_bar(metrics, 'classification')
        
        # 3. Prédictions vs Réelles (pour classification binaire ou avec peu de classes)
        if len(np.unique(y_test)) <= 10:
            images['predictions_comparison'] = self._plot_predictions_comparison(
                results['y_test'], results['y_pred'], 'classification'
            )
        
        return images
    
    def _create_regression_viz(self, results):
        """
        Create regression visualizations for continuous prediction tasks
        Includes actual vs predicted scatter, metrics, and residual analysis
        """
        images = {}
        
        # 1. Scatter plot : Prédictions vs Réelles
        images['predictions_scatter'] = self._plot_regression_scatter(
            results['y_test'], results['y_pred']
        )
        
        # 2. Comparaison des métriques (R², RMSE, MAE)
        metrics = results.get('metrics', {})
        if metrics:
            images['metrics_comparison'] = self._plot_metrics_bar(metrics, 'regression')
        
        # 3. Résidus - Critical for regression diagnosis
        images['residuals'] = self._plot_residuals(
            results['y_test'], results['y_pred']
        )
        
        return images
    
    def _create_clustering_viz(self, results):
        """
        Create clustering visualizations for unsupervised tasks
        Includes unsupervised metrics only - NO ground truth labels used
        """
        images = {}
        
        # 1. Silhouette score and cluster validation metrics (unsupervised only)
        metrics = results.get('metrics', {})
        if metrics:
            images['metrics_comparison'] = self._plot_metrics_bar(metrics, 'clustering')
        
        # 2. Cluster validation curve (if available)
        cluster_validation = results.get('cluster_validation', [])
        if cluster_validation:
            images['cluster_validation'] = self._plot_cluster_validation(cluster_validation)
        
        return images
    
    def _plot_confusion_matrix(self, cm):
        """Trace la matrice de confusion style Power BI"""
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        # Utiliser une palette de couleurs moderne
        sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', cbar=True,
                   cbar_kws={'label': 'Nombre d\'observations'},
                   linewidths=2, linecolor='#334155', ax=ax,
                   annot_kws={'color': 'white', 'fontsize': 12, 'fontweight': 'bold'})
        
        plt.title('Matrice de Confusion', fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
        plt.ylabel('Vraies valeurs', fontsize=12, fontweight='600', color='#cbd5e1')
        plt.xlabel('Prédictions', fontsize=12, fontweight='600', color='#cbd5e1')
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _plot_metrics_bar(self, metrics, problem_type):
        """Trace un graphique en barres des métriques style Power BI"""
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        # Filtrer les métriques pertinentes
        if problem_type == 'classification':
            metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
            metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score (Weighted)']
            colors = ['#6366f1', '#06b6d4', '#10b981', '#8b5cf6']
        elif problem_type == 'regression':
            metric_names = ['r2_score', 'rmse', 'mae']
            metric_labels = ['R² Score', 'RMSE', 'MAE']
            colors = ['#6366f1', '#ec4899', '#f59e0b']
        else:  # clustering
            metric_names = ['silhouette_score']
            metric_labels = ['Silhouette Score']
            colors = ['#6366f1']
        
        values = [metrics.get(m, 0) for m in metric_names]
        
        # Créer un gradient pour les barres
        bars = ax.bar(metric_labels, values, color=colors[:len(values)], 
                     edgecolor='#334155', linewidth=2, alpha=0.9)
        
        # Ajouter un effet de glow
        for bar in bars:
            bar.set_edgecolor('#6366f1')
            bar.set_linewidth(2)
        
        ax.set_title('Métriques de Performance', fontsize=16, fontweight='bold', 
                    pad=20, color='#f1f5f9')
        ax.set_ylabel('Score', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        
        # Ajouter les valeurs sur les barres avec style
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.02,
                   f'{val:.3f}', ha='center', va='bottom',
                   fontsize=11, fontweight='bold', color='#f1f5f9')
        
        # Style des axes
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _plot_predictions_comparison(self, y_test, y_pred, problem_type):
        """Compare les prédictions aux vraies valeurs style Power BI"""
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        y_test = np.array(y_test).tolist() if isinstance(y_test, np.ndarray) else list(y_test)
        y_pred = np.array(y_pred).tolist() if isinstance(y_pred, np.ndarray) else list(y_pred)
        
        if problem_type == 'classification':
            # Pour classification : histogramme groupé
            unique_labels = sorted(set(y_test + y_pred))
            x = np.arange(len(unique_labels))
            width = 0.35
            
            test_counts = [y_test.count(label) for label in unique_labels]
            pred_counts = [y_pred.count(label) for label in unique_labels]
            
            bars1 = ax.bar(x - width/2, test_counts, width, label='Vraies valeurs', 
                          alpha=0.9, color='#6366f1', edgecolor='#334155', linewidth=2)
            bars2 = ax.bar(x + width/2, pred_counts, width, label='Prédictions', 
                          alpha=0.9, color='#8b5cf6', edgecolor='#334155', linewidth=2)
            
            # Ajouter les valeurs sur les barres
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    if height > 0:
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{int(height)}', ha='center', va='bottom',
                               fontsize=10, fontweight='bold', color='#f1f5f9')
            
            ax.set_xlabel('Classes', fontsize=12, fontweight='600', color='#cbd5e1')
            ax.set_ylabel('Fréquence', fontsize=12, fontweight='600', color='#cbd5e1')
            ax.set_title('Distribution des Classes : Vraies vs Prédites', 
                        fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
            ax.set_xticks(x)
            ax.set_xticklabels(unique_labels, color='#cbd5e1')
            ax.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
        else:
            # Pour régression : scatter plot
            ax.scatter(y_test, y_pred, alpha=0.7, s=80, c='#6366f1', 
                      edgecolors='#334155', linewidth=1)
            min_val = min(min(y_test), min(y_pred))
            max_val = max(max(y_test), max(y_pred))
            ax.plot([min_val, max_val], [min_val, max_val], '--', lw=3, 
                   color='#ec4899', label='Ligne parfaite', alpha=0.8)
            ax.set_xlabel('Vraies valeurs', fontsize=12, fontweight='600', color='#cbd5e1')
            ax.set_ylabel('Prédictions', fontsize=12, fontweight='600', color='#cbd5e1')
            ax.set_title('Prédictions vs Vraies valeurs', 
                        fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
            ax.legend(loc='upper left', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
        
        ax.grid(True, alpha=0.3, color='#334155')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _plot_regression_scatter(self, y_test, y_pred):
        """Scatter plot pour la régression style Power BI"""
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        # Scatter avec gradient de couleur
        scatter = ax.scatter(y_test, y_pred, alpha=0.7, s=80, 
                            c=y_pred, cmap='viridis', edgecolors='#334155', linewidth=1)
        
        # Ligne de référence (y=x)
        min_val = min(min(y_test), min(y_pred))
        max_val = max(max(y_test), max(y_pred))
        ax.plot([min_val, max_val], [min_val, max_val], 
               '--', lw=3, color='#ec4899', label='Ligne parfaite', alpha=0.8)
        
        ax.set_xlabel('Vraies valeurs', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_ylabel('Prédictions', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_title('Prédictions vs Vraies valeurs (Régression)', 
                    fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
        ax.legend(loc='upper left', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
        ax.grid(True, alpha=0.3, color='#334155')
        
        # Style des axes
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Valeur prédite', color='#cbd5e1', fontsize=10)
        cbar.ax.yaxis.set_tick_params(color='#cbd5e1')
        cbar.outline.set_edgecolor('#334155')
        
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _plot_residuals(self, y_test, y_pred):
        """Trace les résidus style Power BI"""
        residuals = np.array(y_test) - np.array(y_pred)
        
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        # Scatter avec gradient
        scatter = ax.scatter(y_pred, residuals, alpha=0.7, s=80,
                           c=residuals, cmap='RdYlGn', edgecolors='#334155', linewidth=1)
        
        # Ligne de référence à zéro
        ax.axhline(y=0, color='#ec4899', linestyle='--', lw=3, alpha=0.8, label='Ligne de référence')
        
        ax.set_xlabel('Prédictions', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_ylabel('Résidus', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_title('Graphique des Résidus', fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
        ax.legend(loc='best', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
        ax.grid(True, alpha=0.3, color='#334155')
        
        # Style des axes
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Valeur du résidu', color='#cbd5e1', fontsize=10)
        cbar.ax.yaxis.set_tick_params(color='#cbd5e1')
        cbar.outline.set_edgecolor('#334155')
        
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _plot_cluster_validation(self, cluster_validation):
        """
        Plot silhouette scores for different cluster counts
        Used to determine optimal number of clusters
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#1e293b')
        
        ks = [item['k'] for item in cluster_validation]
        scores = [item['silhouette'] for item in cluster_validation]
        
        bars = ax.plot(ks, scores, marker='o', linewidth=3, markersize=10,
                      color='#6366f1', markerfacecolor='#8b5cf6',
                      markeredgecolor='#334155', markeredgewidth=2)
        
        # Highlight best k
        best_idx = np.argmax(scores)
        ax.scatter([ks[best_idx]], [scores[best_idx]], s=300, 
                  color='#10b981', marker='*', edgecolors='#334155',
                  linewidth=2, zorder=5, label=f'Optimal k={ks[best_idx]}')
        
        ax.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_ylabel('Silhouette Score', fontsize=12, fontweight='600', color='#cbd5e1')
        ax.set_title('Cluster Validation - Silhouette Score vs k', 
                    fontsize=16, fontweight='bold', pad=20, color='#f1f5f9')
        ax.legend(loc='best', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
        ax.grid(True, alpha=0.3, color='#334155')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        
        plt.tight_layout()
        return self._fig_to_base64()
    
    def _fig_to_base64(self):
        """Convertit une figure matplotlib en base64"""
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        return img_base64
