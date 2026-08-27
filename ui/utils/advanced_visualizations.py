"""
Module de visualisations avancées par modèle
Génère des graphiques spécifiques pour chaque type de modèle
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from io import BytesIO
import base64
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    silhouette_samples, silhouette_score
)
from sklearn.decomposition import PCA
from sklearn.tree import plot_tree

# Configuration du style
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


class AdvancedVisualizer:
    """Classe pour créer des visualisations avancées spécifiques par modèle"""
    
    def __init__(self):
        pass
    
    def create_model_specific_visualizations(self, results, model_name, X_train=None, X_test=None, feature_names=None):
        """
        Crée des visualisations spécifiques selon le modèle
        
        Parameters:
        -----------
        results : dict
            Résultats de l'entraînement
        model_name : str
            Nom du modèle
        X_train : array, optional
            Données d'entraînement (pour certaines visualisations)
        X_test : array, optional
            Données de test
        feature_names : list, optional
            Noms des features
            
        Returns:
        --------
        dict : Dictionnaire avec les images encodées en base64
        """
        images = {}
        problem_type = results.get('problem_type')
        model = results.get('model')
        
        if model is None:
            return images
        
        try:
            if model_name == 'decision_tree':
                images.update(self._decision_tree_viz(results, model, X_test, feature_names))
            elif model_name == 'kmeans':
                images.update(self._kmeans_viz(results, model, X_test, feature_names))
            elif model_name == 'knn':
                images.update(self._knn_viz(results, model, X_test, X_train, problem_type))
            elif model_name == 'random_forest':
                images.update(self._random_forest_viz(results, model, X_test, feature_names, problem_type))
            elif model_name == 'svm':
                images.update(self._svm_viz(results, model, X_test, problem_type))
            elif model_name == 'naive_bayes':
                images.update(self._naive_bayes_viz(results, model, X_test, problem_type))
            elif model_name == 'neural_network':
                images.update(self._neural_network_viz(results, model, X_test, problem_type))
            elif model_name in ['linear_regression', 'logistic_regression']:
                images.update(self._regression_viz(results, model, X_test, problem_type))
        except Exception as e:
            print(f"⚠️ Erreur lors de la création des visualisations pour {model_name}: {str(e)}")
        
        return images
    
    def _decision_tree_viz(self, results, model, X_test, feature_names):
        """Visualisations spécifiques pour Decision Tree"""
        images = {}
        problem_type = results.get('problem_type')
        
        try:
            # 1. Visualisation de l'arbre (simplifiée)
            if hasattr(model, 'tree_') and feature_names:
                fig, ax = plt.subplots(figsize=(20, 10))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                plot_tree(model, max_depth=3, feature_names=feature_names[:model.n_features_in_],
                         filled=True, ax=ax, fontsize=8)
                plt.title('Structure de l\'Arbre de Décision (profondeur max: 3)', 
                         fontsize=14, fontweight='bold', color='#f1f5f9', pad=20)
                plt.tight_layout()
                images['decision_tree_structure'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur visualisation arbre: {e}")
        
        try:
            # 2. Importance des features
            if hasattr(model, 'feature_importances_') and feature_names:
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1][:15]  # Top 15
                
                fig, ax = plt.subplots(figsize=(12, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                bars = ax.barh(range(len(indices)), importances[indices], 
                              color='#6366f1', edgecolor='#334155', linewidth=2)
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels([feature_names[i] if i < len(feature_names) else f'Feature {i}' 
                                   for i in indices], color='#cbd5e1')
                ax.set_xlabel('Importance', fontsize=12, fontweight='600', color='#cbd5e1')
                ax.set_title('Importance des Features (Top 15)', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.grid(True, alpha=0.3, color='#334155', axis='x')
                plt.tight_layout()
                images['feature_importance'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur importance features: {e}")
        
        try:
            # 3. Courbe ROC (classification)
            if problem_type == 'classification' and hasattr(model, 'predict_proba'):
                y_test = np.array(results.get('y_test', []))
                y_pred = np.array(results.get('y_pred', []))
                if len(np.unique(y_test)) == 2:
                    y_proba = model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                    roc_auc = auc(fpr, tpr)
                    
                    fig, ax = plt.subplots(figsize=(10, 8))
                    fig.patch.set_facecolor('#1e293b')
                    ax.set_facecolor('#1e293b')
                    
                    ax.plot(fpr, tpr, color='#6366f1', lw=3, label=f'ROC (AUC = {roc_auc:.3f})')
                    ax.plot([0, 1], [0, 1], '--', color='#ec4899', lw=2, label='Random')
                    ax.set_xlabel('False Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_ylabel('True Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_title('Courbe ROC - Decision Tree', 
                               fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                    ax.legend(loc='lower right', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                    ax.grid(True, alpha=0.3, color='#334155')
                    plt.tight_layout()
                    images['roc_curve'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur ROC: {e}")
        
        try:
            # 4. Prédictions vs Réelles (régression)
            if problem_type == 'regression':
                y_test = np.array(results.get('y_test', []))
                y_pred = np.array(results.get('y_pred', []))
                
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                ax.scatter(y_test, y_pred, alpha=0.6, s=60, c='#6366f1', edgecolors='#334155')
                min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], '--', 
                       color='#ec4899', lw=2, label='Ligne parfaite')
                ax.set_xlabel('Valeurs réelles', fontsize=12, color='#cbd5e1')
                ax.set_ylabel('Prédictions', fontsize=12, color='#cbd5e1')
                ax.set_title('Prédictions vs Valeurs réelles', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.legend(framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                ax.grid(True, alpha=0.3, color='#334155')
                plt.tight_layout()
                images['predictions_vs_real'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur prédictions vs réelles: {e}")
        
        try:
            # 5. Résidus (régression)
            if problem_type == 'regression':
                y_test = np.array(results.get('y_test', []))
                y_pred = np.array(results.get('y_pred', []))
                residuals = y_test - y_pred
                
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                ax.scatter(y_pred, residuals, alpha=0.6, s=60, c='#6366f1', edgecolors='#334155')
                ax.axhline(y=0, color='#ec4899', linestyle='--', lw=2)
                ax.set_xlabel('Prédictions', fontsize=12, color='#cbd5e1')
                ax.set_ylabel('Résidus', fontsize=12, color='#cbd5e1')
                ax.set_title('Analyse des Résidus', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.grid(True, alpha=0.3, color='#334155')
                plt.tight_layout()
                images['residuals'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur résidus: {e}")
        
        return images
    
    def _kmeans_viz(self, results, model, X_test, feature_names):
        """Visualisations spécifiques pour K-Means"""
        images = {}
        
        try:
            # 1. Visualisation des clusters avec PCA
            if X_test is not None and X_test.shape[1] > 1:
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X_test)
                clusters = np.array(results.get('y_pred', []))
                
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, 
                                   cmap='viridis', alpha=0.7, s=60, edgecolors='#334155')
                
                if hasattr(model, 'cluster_centers_'):
                    centers_pca = pca.transform(model.cluster_centers_)
                    ax.scatter(centers_pca[:, 0], centers_pca[:, 1], 
                             marker='X', s=300, c='red', edgecolors='white', linewidth=2,
                             label='Centres de clusters')
                
                ax.set_xlabel('PCA Component 1', fontsize=12, color='#cbd5e1')
                ax.set_ylabel('PCA Component 2', fontsize=12, color='#cbd5e1')
                ax.set_title('Clusters K-Means (Visualisation PCA)', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.legend(framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                ax.grid(True, alpha=0.3, color='#334155')
                plt.colorbar(scatter, ax=ax, label='Cluster')
                plt.tight_layout()
                images['clusters_pca'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur visualisation clusters PCA: {e}")
        
        try:
            # 2. Distribution des clusters
            clusters = np.array(results.get('y_pred', []))
            unique, counts = np.unique(clusters, return_counts=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor('#1e293b')
            ax.set_facecolor('#1e293b')
            
            bars = ax.bar(unique, counts, color='#6366f1', edgecolor='#334155', linewidth=2)
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(count)}', ha='center', va='bottom',
                       fontsize=11, fontweight='bold', color='#f1f5f9')
            
            ax.set_xlabel('Cluster', fontsize=12, color='#cbd5e1')
            ax.set_ylabel('Nombre d\'échantillons', fontsize=12, color='#cbd5e1')
            ax.set_title('Distribution des Clusters', 
                       fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
            ax.grid(True, alpha=0.3, color='#334155', axis='y')
            plt.tight_layout()
            images['cluster_distribution'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur distribution clusters: {e}")
        
        return images
    
    def _knn_viz(self, results, model, X_test, X_train, problem_type):
        """Visualisations spécifiques pour KNN"""
        images = {}
        
        try:
            # 1. Matrice de confusion (classification)
            if problem_type == 'classification':
                y_test = np.array(results.get('y_test', []))
                y_pred = np.array(results.get('y_pred', []))
                
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', cbar=True,
                           cbar_kws={'label': 'Nombre'}, ax=ax,
                           annot_kws={'color': 'white', 'fontsize': 12, 'fontweight': 'bold'})
                ax.set_title('Matrice de Confusion - KNN', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.set_ylabel('Vraies valeurs', fontsize=12, color='#cbd5e1')
                ax.set_xlabel('Prédictions', fontsize=12, color='#cbd5e1')
                plt.tight_layout()
                images['confusion_matrix'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur matrice confusion KNN: {e}")
        
        try:
            # 2. Courbe ROC (classification binaire)
            if problem_type == 'classification' and hasattr(model, 'predict_proba'):
                y_test = np.array(results.get('y_test', []))
                if len(np.unique(y_test)) == 2:
                    y_proba = model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                    roc_auc = auc(fpr, tpr)
                    
                    fig, ax = plt.subplots(figsize=(10, 8))
                    fig.patch.set_facecolor('#1e293b')
                    ax.set_facecolor('#1e293b')
                    
                    ax.plot(fpr, tpr, color='#6366f1', lw=3, label=f'ROC (AUC = {roc_auc:.3f})')
                    ax.plot([0, 1], [0, 1], '--', color='#ec4899', lw=2, label='Random')
                    ax.set_xlabel('False Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_ylabel('True Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_title('Courbe ROC - KNN', 
                               fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                    ax.legend(loc='lower right', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                    ax.grid(True, alpha=0.3, color='#334155')
                    plt.tight_layout()
                    images['roc_curve'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur ROC KNN: {e}")
        
        return images
    
    def _random_forest_viz(self, results, model, X_test, feature_names, problem_type):
        """Visualisations spécifiques pour Random Forest"""
        images = {}
        
        try:
            # Feature importance
            if hasattr(model, 'feature_importances_') and feature_names:
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1][:15]
                
                fig, ax = plt.subplots(figsize=(12, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                bars = ax.barh(range(len(indices)), importances[indices], 
                              color='#10b981', edgecolor='#334155', linewidth=2)
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels([feature_names[i] if i < len(feature_names) else f'Feature {i}' 
                                   for i in indices], color='#cbd5e1')
                ax.set_xlabel('Importance', fontsize=12, color='#cbd5e1')
                ax.set_title('Importance des Features - Random Forest (Top 15)', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.grid(True, alpha=0.3, color='#334155', axis='x')
                plt.tight_layout()
                images['feature_importance'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur feature importance RF: {e}")
        
        return images
    
    def _svm_viz(self, results, model, X_test, problem_type):
        """Visualisations spécifiques pour SVM"""
        images = {}
        
        try:
            # Courbe ROC si classification binaire
            if problem_type == 'classification' and hasattr(model, 'decision_function'):
                y_test = np.array(results.get('y_test', []))
                if len(np.unique(y_test)) == 2:
                    y_scores = model.decision_function(X_test)
                    fpr, tpr, _ = roc_curve(y_test, y_scores)
                    roc_auc = auc(fpr, tpr)
                    
                    fig, ax = plt.subplots(figsize=(10, 8))
                    fig.patch.set_facecolor('#1e293b')
                    ax.set_facecolor('#1e293b')
                    
                    ax.plot(fpr, tpr, color='#6366f1', lw=3, label=f'ROC (AUC = {roc_auc:.3f})')
                    ax.plot([0, 1], [0, 1], '--', color='#ec4899', lw=2, label='Random')
                    ax.set_xlabel('False Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_ylabel('True Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_title('Courbe ROC - SVM', 
                               fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                    ax.legend(loc='lower right', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                    ax.grid(True, alpha=0.3, color='#334155')
                    plt.tight_layout()
                    images['roc_curve'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur ROC SVM: {e}")
        
        return images
    
    def _naive_bayes_viz(self, results, model, X_test, problem_type):
        """Visualisations spécifiques pour Naive Bayes"""
        images = {}
        
        try:
            # Courbe ROC si classification binaire
            if problem_type == 'classification' and hasattr(model, 'predict_proba'):
                y_test = np.array(results.get('y_test', []))
                if len(np.unique(y_test)) == 2:
                    y_proba = model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                    roc_auc = auc(fpr, tpr)
                    
                    fig, ax = plt.subplots(figsize=(10, 8))
                    fig.patch.set_facecolor('#1e293b')
                    ax.set_facecolor('#1e293b')
                    
                    ax.plot(fpr, tpr, color='#6366f1', lw=3, label=f'ROC (AUC = {roc_auc:.3f})')
                    ax.plot([0, 1], [0, 1], '--', color='#ec4899', lw=2, label='Random')
                    ax.set_xlabel('False Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_ylabel('True Positive Rate', fontsize=12, color='#cbd5e1')
                    ax.set_title('Courbe ROC - Naive Bayes', 
                               fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                    ax.legend(loc='lower right', framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                    ax.grid(True, alpha=0.3, color='#334155')
                    plt.tight_layout()
                    images['roc_curve'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur ROC Naive Bayes: {e}")
        
        return images
    
    def _neural_network_viz(self, results, model, X_test, problem_type):
        """Visualisations spécifiques pour Neural Network"""
        images = {}
        
        try:
            # Learning curve (loss curve)
            if hasattr(model, 'loss_curve_') and model.loss_curve_ is not None:
                fig, ax = plt.subplots(figsize=(12, 6))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                ax.plot(model.loss_curve_, color='#6366f1', lw=2)
                ax.set_xlabel('Itérations', fontsize=12, color='#cbd5e1')
                ax.set_ylabel('Loss', fontsize=12, color='#cbd5e1')
                ax.set_title('Courbe de Perte (Learning Curve)', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.grid(True, alpha=0.3, color='#334155')
                plt.tight_layout()
                images['learning_curve'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur learning curve: {e}")
        
        return images
    
    def _regression_viz(self, results, model, X_test, problem_type):
        """Visualisations spécifiques pour régression"""
        images = {}
        
        try:
            if problem_type == 'regression':
                y_test = np.array(results.get('y_test', []))
                y_pred = np.array(results.get('y_pred', []))
                
                # Scatter plot
                fig, ax = plt.subplots(figsize=(10, 8))
                fig.patch.set_facecolor('#1e293b')
                ax.set_facecolor('#1e293b')
                
                ax.scatter(y_test, y_pred, alpha=0.6, s=60, c='#6366f1', edgecolors='#334155')
                min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], '--', 
                       color='#ec4899', lw=2, label='Ligne parfaite')
                ax.set_xlabel('Valeurs réelles', fontsize=12, color='#cbd5e1')
                ax.set_ylabel('Prédictions', fontsize=12, color='#cbd5e1')
                ax.set_title('Prédictions vs Valeurs réelles', 
                           fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
                ax.legend(framealpha=0.9, facecolor='#1e293b', edgecolor='#334155')
                ax.grid(True, alpha=0.3, color='#334155')
                plt.tight_layout()
                images['predictions_vs_real'] = self._fig_to_base64()
        except Exception as e:
            print(f"   Erreur visualisation régression: {e}")
        
        return images
    
    def _fig_to_base64(self):
        """Convertit une figure matplotlib en base64"""
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#1e293b')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        return img_base64
