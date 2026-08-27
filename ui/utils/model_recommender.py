"""
Module de recommandation intelligente de modèles
Analyse les caractéristiques du dataset pour recommander des modèles
"""

import numpy as np
import pandas as pd


class ModelRecommender:
    """Recommande des modèles basés sur les caractéristiques du dataset"""
    
    def __init__(self):
        pass
    
    def recommend_model(self, X, y, problem_type):
        """
        Recommande un modèle basé sur les caractéristiques du dataset
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Features
        y : pandas.Series
            Target
        problem_type : str
            Type de problème ('classification', 'regression', 'clustering')
            
        Returns:
        --------
        dict : Recommandations avec messages
        """
        recommendations = {
            'recommended_models': [],
            'messages': [],
            'reasoning': {}
        }
        
        # Analyser les caractéristiques du dataset
        n_samples = len(X)
        n_features = X.shape[1] if hasattr(X, 'shape') else len(X.columns) if isinstance(X, pd.DataFrame) else 0
        n_classes = len(np.unique(y)) if y is not None else 0
        
        # Caractéristiques numériques
        if isinstance(X, pd.DataFrame):
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            categorical_cols = X.select_dtypes(include=['object']).columns
            n_numeric = len(numeric_cols)
            n_categorical = len(categorical_cols)
        else:
            n_numeric = n_features
            n_categorical = 0
        
        # Recommandations selon le type de problème
        if problem_type == 'classification':
            recommendations.update(self._recommend_classification(
                n_samples, n_features, n_classes, n_numeric, n_categorical
            ))
        elif problem_type == 'regression':
            recommendations.update(self._recommend_regression(
                n_samples, n_features, n_numeric, n_categorical
            ))
        elif problem_type == 'clustering':
            recommendations.update(self._recommend_clustering(
                n_samples, n_features, n_numeric, n_categorical
            ))
        
        return recommendations
    
    def _recommend_classification(self, n_samples, n_features, n_classes, n_numeric, n_categorical):
        """Recommandations pour la classification"""
        recommendations = {
            'recommended_models': [],
            'messages': [],
            'reasoning': {}
        }
        
        # Random Forest - souvent performant
        if n_samples > 100 and n_features > 2:
            recommendations['recommended_models'].append('random_forest')
            recommendations['messages'].append(
                "🌲 <strong>Random Forest</strong> est souvent performant pour ce dataset car "
                "les relations semblent non linéaires et vous avez suffisamment de données."
            )
            recommendations['reasoning']['random_forest'] = \
                f"Dataset avec {n_samples} échantillons et {n_features} features - Random Forest gère bien la complexité"
        
        # SVM - pour datasets avec beaucoup de features
        if n_features > 10:
            recommendations['recommended_models'].append('svm')
            recommendations['messages'].append(
                "🔷 <strong>SVM</strong> est fréquemment utilisé pour ce type de données avec "
                f"un nombre élevé de features ({n_features})."
            )
            recommendations['reasoning']['svm'] = \
                f"Nombre élevé de features ({n_features}) - SVM performe bien en haute dimension"
        
        # Logistic Regression - bon point de départ
        if n_samples < 10000:
            recommendations['recommended_models'].append('logistic_regression')
            recommendations['messages'].append(
                "📊 <strong>Logistic Regression</strong> est un bon point de départ, mais peut "
                "sous-performer si les données sont complexes ou non linéaires."
            )
            recommendations['reasoning']['logistic_regression'] = \
                f"Dataset de taille modérée ({n_samples} échantillons) - bon pour commencer"
        
        # Decision Tree - interprétable
        if n_features < 20:
            recommendations['recommended_models'].append('decision_tree')
            recommendations['messages'].append(
                "🌳 <strong>Decision Tree</strong> offre une bonne interprétabilité et fonctionne "
                "bien avec un nombre modéré de features."
            )
            recommendations['reasoning']['decision_tree'] = \
                f"Nombre modéré de features ({n_features}) - Decision Tree reste interprétable"
        
        # Neural Network - pour datasets complexes
        if n_samples > 1000 and n_features > 5:
            recommendations['recommended_models'].append('neural_network')
            recommendations['messages'].append(
                "🧠 <strong>Neural Network</strong> peut capturer des relations complexes, "
                "mais nécessite plus de données et de temps d'entraînement."
            )
            recommendations['reasoning']['neural_network'] = \
                f"Dataset suffisamment grand ({n_samples} échantillons) pour un réseau de neurones"
        
        # Naive Bayes - pour datasets avec beaucoup de features catégorielles
        if n_categorical > n_numeric:
            recommendations['recommended_models'].append('naive_bayes')
            recommendations['messages'].append(
                "📈 <strong>Naive Bayes</strong> fonctionne bien avec des features catégorielles "
                "et est rapide à entraîner."
            )
            recommendations['reasoning']['naive_bayes'] = \
                f"Plus de features catégorielles ({n_categorical}) que numériques ({n_numeric})"
        
        # KNN - pour datasets petits à moyens
        if n_samples < 10000:
            recommendations['recommended_models'].append('knn')
            recommendations['messages'].append(
                "🔍 <strong>KNN</strong> est simple et efficace pour des datasets de taille modérée, "
                "mais peut être lent avec beaucoup de données."
            )
            recommendations['reasoning']['knn'] = \
                f"Dataset de taille modérée ({n_samples} échantillons) - KNN reste efficace"
        
        return recommendations
    
    def _recommend_regression(self, n_samples, n_features, n_numeric, n_categorical):
        """Recommandations pour la régression"""
        recommendations = {
            'recommended_models': [],
            'messages': [],
            'reasoning': {}
        }
        
        # Random Forest - souvent performant pour régression
        if n_samples > 100:
            recommendations['recommended_models'].append('random_forest')
            recommendations['messages'].append(
                "🌲 <strong>Random Forest</strong> capture bien les relations non linéaires "
                "et est robuste aux outliers."
            )
        
        # Linear Regression - bon point de départ
        recommendations['recommended_models'].append('linear_regression')
        recommendations['messages'].append(
            "📊 <strong>Linear Regression</strong> est un excellent point de départ pour la régression. "
            "Si les performances sont faibles, considérez des modèles non linéaires."
        )
        
        # Neural Network - pour relations complexes
        if n_samples > 500 and n_features > 3:
            recommendations['recommended_models'].append('neural_network')
            recommendations['messages'].append(
                "🧠 <strong>Neural Network</strong> peut modéliser des relations complexes "
                "mais nécessite plus de données."
            )
        
        return recommendations
    
    def _recommend_clustering(self, n_samples, n_features, n_numeric, n_categorical):
        """Recommandations pour le clustering"""
        recommendations = {
            'recommended_models': [],
            'messages': [],
            'reasoning': {}
        }
        
        # K-Means - standard pour clustering
        recommendations['recommended_models'].append('kmeans')
        recommendations['messages'].append(
            "🎯 <strong>K-Means</strong> est le standard pour le clustering. "
            "Assurez-vous de normaliser vos données pour de meilleurs résultats."
        )
        
        return recommendations
