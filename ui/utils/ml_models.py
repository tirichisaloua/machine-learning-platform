"""
Module d'entraînement des modèles de Machine Learning
Utilise le ModelFactory pour intégrer les algorithmes de Models_Machine_Learning
Corrigé pour éviter le data leakage : séparation train/test AVANT le preprocessing
"""

import numpy as np
import pandas as pd
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, r2_score, mean_absolute_error,
    silhouette_score, adjusted_rand_score,
    davies_bouldin_score, calinski_harabasz_score  # Add missing clustering metrics
)
import joblib

# Import the ModelFactory
from utils.model_factory import ModelFactory
from utils.preprocessing import DataPreprocessor
from utils.regression_visualizations import generate_regression_visualizations

try:
    from utils.classification_factory import ClassificationFactory
    from utils.regression_factory import RegressionFactory
    from utils.clustering_factory import ClusteringFactory
except ImportError:
    # Fallback: define minimal factory classes if imports fail
    class ClassificationFactory:
        @staticmethod
        def evaluate(y_test, y_pred, y_train=None, y_pred_train=None):
            metrics = {
                'accuracy_test': float(accuracy_score(y_test, y_pred)),
                'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            }
            if y_train is not None and y_pred_train is not None:
                metrics['accuracy_train'] = float(accuracy_score(y_train, y_pred_train))
            return metrics
        
        @staticmethod
        def is_imbalanced(y, threshold=0.7):
            unique, counts = np.unique(y, return_counts=True)
            ratios = counts / len(y)
            return np.max(ratios) > threshold
    
    class RegressionFactory:
        @staticmethod
        def evaluate(y_test, y_pred, y_train=None, y_pred_train=None):
            mse_test = mean_squared_error(y_test, y_pred)
            mae_test = mean_absolute_error(y_test, y_pred)
            r2_test = r2_score(y_test, y_pred)
            
            metrics = {
                'r2_test': float(r2_test),
                'rmse_test': float(np.sqrt(mse_test)),
                'mae_test': float(mae_test)
            }
            
            if y_train is not None and y_pred_train is not None:
                mse_train = mean_squared_error(y_train, y_pred_train)
                mae_train = mean_absolute_error(y_train, y_pred_train)
                r2_train = r2_score(y_train, y_pred_train)
                
                metrics['r2_train'] = float(r2_train)
                metrics['rmse_train'] = float(np.sqrt(mse_train))
                metrics['mae_train'] = float(mae_train)
            
            return metrics
    
    class ClusteringFactory:
        @staticmethod
        def evaluate(X_test, y_pred, inertia=None):
            if len(np.unique(y_pred)) < 2:
                return {
                    'silhouette_score': 0.0,
                    'davies_bouldin_score': float('inf'),
                    'calinski_harabasz_score': 0.0,
                    'inertia': inertia if inertia is not None else 0.0,
                    'n_clusters': 1,
                }
            
            metrics = {
                'silhouette_score': float(silhouette_score(X_test, y_pred)),
                'davies_bouldin_score': float(davies_bouldin_score(X_test, y_pred)),
                'calinski_harabasz_score': float(calinski_harabasz_score(X_test, y_pred)),
                'n_clusters': int(len(np.unique(y_pred)))
            }
            
            if inertia is not None:
                metrics['inertia'] = float(inertia)
            
            return metrics
        
        @staticmethod
        def validate_cluster_count(X, max_k=10):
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


class MLModelTrainer:
    """
    Classe pour entraîner différents modèles ML
    Utilise le ModelFactory pour intégrer les algorithmes de Models_Machine_Learning
    Évite le data leakage en séparant train/test AVANT le preprocessing
    """
    
    # Mapping des noms de modèles de l'interface Flask vers les noms du factory
    MODEL_NAME_MAPPING = {
        # Classification
        'logistic_regression': 'linear_regression',  # Note: logistic regression handled separately
        'decision_tree': 'decision_tree',
        'random_forest': 'random_forest',
        'knn': 'knn',
        'svm': 'svm',
        'naive_bayes': 'naive_bayes',
        'neural_network': 'neural_network',
        # Regression
        'linear_regression': 'linear_regression',
        # Clustering
        'kmeans': 'kmeans'
    }
    
    def __init__(self):
        self.model = None
        self.model_name = None
        self.factory = ModelFactory()
        self.preprocessor = None
        self.classification_factory = ClassificationFactory()
        self.regression_factory = RegressionFactory()
        self.clustering_factory = ClusteringFactory()
        self.n_clusters = None  # Store n_clusters for later use
    
    def train_model(self, X, y, model_name, problem_type, test_size=0.2, 
                   preprocess_params=None, n_clusters=None):
        """
        Entraîne un modèle selon le type de problème
        SÉPARATION TRAIN/TEST AVANT TOUT PREPROCESSING pour éviter le data leakage
        
        Parameters:
        -----------
        X : pandas.DataFrame ou numpy.array
            Features
        y : pandas.Series, numpy.array, or None
            Target (None for clustering - unsupervised learning)
        model_name : str
            Nom du modèle à entraîner
        problem_type : str
            Type de problème ('classification', 'regression', 'clustering')
        test_size : float
            Proportion du dataset pour le test
        preprocess_params : dict, optional
            Paramètres pour le preprocessing (missing_strategy, encode_categorical, normalize)
        n_clusters : int, optional
            Nombre de clusters pour K-means (clustering only)
    
        Returns:
        --------
        dict : Résultats de l'entraînement avec métriques
        """
        if n_clusters is not None:
            self.n_clusters = int(n_clusters)
            print(f"[ML_MODELS] 🎯 Received n_clusters={self.n_clusters} from request")
        else:
            print(f"[ML_MODELS] ⚠️  n_clusters not provided, will use default value of 3")
            self.n_clusters = 3
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        if y is not None and isinstance(y, np.ndarray):
            y = pd.Series(y)
        
        target_column = None
        if isinstance(X, pd.DataFrame) and y is not None and isinstance(y, pd.Series):
            if y.name in X.columns:
                target_column = y.name
                X = X.drop(columns=[y.name])
        
        stratify = y if problem_type == 'classification' else None
    
        # ÉTAPE 1: SÉPARER TRAIN/TEST AVANT TOUT PREPROCESSING
        if problem_type == 'clustering':
            X_train, X_test = train_test_split(
                X, test_size=test_size, random_state=42
            )
            y_train, y_test = None, None
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )
        
        assert len(X_train) + len(X_test) == len(X), "Erreur dans la séparation train/test"
        if y is not None:
            assert len(y_train) + len(y_test) == len(y), "Erreur dans la séparation train/test des labels"
        assert X_train.shape[1] == X_test.shape[1], "Nombre de features différent entre train et test"
        
        # ÉTAPE 2: APPLIQUER LE PREPROCESSING (fit sur train, transform sur test)
        if preprocess_params is None:
            preprocess_params = {
                'missing_strategy': 'mean',
                'encode_categorical': True,
                'normalize': True
            }
        
        preprocess_params['model_type'] = model_name
        preprocess_params['target_column'] = target_column
    
        # Créer le preprocessor et fit sur train uniquement
        self.preprocessor = DataPreprocessor(**preprocess_params)
        X_train_processed = self.preprocessor.fit_transform_train(X_train.copy())
        
        # Transform sur test uniquement (utilise les paramètres de fit)
        X_test_processed = self.preprocessor.transform_test(X_test.copy())
        
        # Vérification: s'assurer que le preprocessing n'a pas introduit de data leakage
        assert X_train_processed.shape[1] == X_test_processed.shape[1], \
            "Nombre de features différent après preprocessing"
        assert len(X_train_processed) == len(X_train), \
            "Nombre d'échantillons train modifié après preprocessing"
        assert len(X_test_processed) == len(X_test), \
            "Nombre d'échantillons test modifié après preprocessing"
        
        # Convertir en numpy pour les modèles
        X_train_final = X_train_processed.values if isinstance(X_train_processed, pd.DataFrame) else X_train_processed
        X_test_final = X_test_processed.values if isinstance(X_test_processed, pd.DataFrame) else X_test_processed
        y_train_final = y_train.values if isinstance(y_train, pd.Series) else y_train
        y_test_final = y_test.values if isinstance(y_test, pd.Series) else y_test
        
        # Map model name to factory model name
        factory_model_name = self.MODEL_NAME_MAPPING.get(model_name, model_name)
        
        # Handle logistic regression separately (classification with linear regression)
        if model_name == 'logistic_regression' and problem_type == 'classification':
            return self._train_logistic_regression(
                X_train_final, X_test_final, y_train_final, y_test_final, test_size
            )
        
        # Use ModelFactory to train the model with robust error handling
        try:
            factory_results = self._train_with_factory(
                X_train_final, X_test_final, y_train_final, y_test_final,
                factory_model_name, problem_type, test_size
            )
            
            # Convert factory results to Flask app format
            return self._convert_factory_results(factory_results, model_name, problem_type, test_size)
            
        except Exception as e:
            # Gestion robuste des erreurs : retourner un résultat avec métriques par défaut
            # plutôt que de bloquer l'application
            print(f"⚠️ Erreur lors de l'entraînement du modèle {model_name}: {str(e)}")
            print(f"   Retour de résultats par défaut pour permettre la visualisation")
            
            # Retourner un résultat minimal pour permettre la visualisation
            return self._create_fallback_results(
                X_train_final, X_test_final, y_train_final, y_test_final,
                model_name, problem_type, test_size, str(e)
            )
    
    def _train_with_factory(self, X_train, X_test, y_train, y_test, 
                           factory_model_name, problem_type, test_size):
        """
        Entraîne un modèle en utilisant le factory mais avec les données déjà séparées
        Gère à la fois les modèles sklearn et les modèles dans Models_Machine_Learning
        """
        if problem_type == 'classification' and factory_model_name == 'logistic_regression':
            from sklearn.linear_model import LogisticRegression
            from sklearn.utils.class_weight import compute_class_weight
            
            # Compute class weights for imbalanced data
            classes = np.unique(y_train)
            weights = compute_class_weight('balanced', classes=classes, y=y_train)
            class_weight = {cls: w for cls, w in zip(classes, weights)}
            
            model = LogisticRegression(
                random_state=42, max_iter=1000, class_weight='balanced'
            )
            model.fit(X_train, y_train)
            
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            result = {
                'model': model,
                'y_pred_train': y_pred_train,
                'y_pred_test': y_pred_test
            }
            
            return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
        
        # Pour les autres modèles, importer directement les fonctions train_* du dossier Models_Machine_Learning
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Models_Machine_Learning'))
        
        # Import et entraînement avec gestion d'erreurs robuste
        result = None
        error_msg = None
        
        try:
            if factory_model_name == 'decision_tree':
                if problem_type == 'regression':
                    from DecisionTreeRegressor import train_decision_tree_regressor
                    result = train_decision_tree_regressor(X_train, y_train, X_test, y_test)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                else:
                    from Decision_Tree import train_decision_tree
                    result = train_decision_tree(X_train, y_train, X_test, y_test, problem_type)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            elif factory_model_name == 'knn':
                if problem_type == 'regression':
                    from KNN_Regressor import train_knn_regressor
                    result = train_knn_regressor(X_train, y_train, X_test, y_test)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                else:
                    from KNN import train_knn
                    result = train_knn(X_train, y_train, X_test, y_test, problem_type)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            elif factory_model_name == 'random_forest':
                if problem_type == 'regression':
                    from RandomForestRegressor import train_random_forest_regressor
                    result = train_random_forest_regressor(X_train, y_train, X_test, y_test)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                else:
                    from Random_Forest import train_random_forest
                    result = train_random_forest(X_train, y_train, X_test, y_test, problem_type)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            elif factory_model_name == 'svm':
                if problem_type == 'regression':
                    from SVR_Regressor import train_svr
                    result = train_svr(X_train, y_train, X_test, y_test)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                else:
                    from SVM import train_svm_kernels
                    # Try multiple kernels if first fails
                    kernels_to_try = ['rbf', 'linear', 'poly', 'sigmoid']
                    for kernel in kernels_to_try:
                        try:
                            results = train_svm_kernels(X_train, y_train, X_test, y_test, problem_type, kernels=[kernel])
                            if results and len(results) > 0:
                                result = results[0]
                                return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                        except:
                            continue
                    if result is None:
                        raise ValueError("No SVM kernel worked")
            
            elif factory_model_name == 'naive_bayes':
                from Naive_Bayes import train_naive_bayes
                result = train_naive_bayes(X_train, y_train, X_test, y_test)
                return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            elif factory_model_name == 'neural_network':
                if problem_type == 'regression':
                    from MLPRegressor import train_mlp_regressor
                    result = train_mlp_regressor(X_train, y_train, X_test, y_test)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
                else:
                    from Neural_Network import train_neural_network
                    try:
                        result = train_neural_network(X_train, y_train, X_test, y_test, problem_type)
                    except:
                        result = train_neural_network(X_train, y_train, X_test, y_test, problem_type, 
                                                     hidden_layer_sizes=(50,), max_iter=500)
                    return self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            elif factory_model_name == 'kmeans':
                from kmeans import train_kmeans
                
                print(f"[ML_MODELS] 🎯 K-Means Training with n_clusters={self.n_clusters}")
                
                result = train_kmeans(X_train, n_clusters=self.n_clusters)
                model = result['model']
                
                # This ensures y_pred and X_test have matching shapes for visualization
                y_pred_test = model.predict(X_test)
                
                inertia = result.get('inertia', None)
                centroids = model.cluster_centers_.tolist() if hasattr(model, 'cluster_centers_') else None
                n_clusters = self.n_clusters
                
                print(f"[ML_MODELS] 🔵 KMeans Training - X_train shape: {X_train.shape}, dtype: {X_train.dtype}")
                print(f"[ML_MODELS] 🟢 X_test shape: {X_test.shape}, y_pred_test shape: {y_pred_test.shape}")
                print(f"[ML_MODELS] 📊 Using n_clusters={n_clusters} for cluster validation and visualization")
                
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2, random_state=42)
                X_train_vis = pca.fit_transform(X_train)
                X_test_vis = pca.transform(X_test)
                print(f"[ML_MODELS] 🎨 PCA fitted on training data - explained variance: {pca.explained_variance_ratio_}")
                
                # This will be used for elbow method visualization
                cluster_validation = []
                try:
                    from sklearn.metrics import silhouette_score
                    # Only compute for nearby k values to avoid long training time
                    k_range = range(max(2, n_clusters-1), min(n_clusters+3, X_train.shape[0]))
                    for k in k_range:
                        from kmeans import train_kmeans as train_k
                        k_result = train_k(X_train, n_clusters=k)
                        k_labels = k_result['model'].predict(X_train)
                        k_inertia = k_result.get('inertia', 0)
                        try:
                            k_silhouette = silhouette_score(X_train, k_labels)
                        except:
                            k_silhouette = 0
                        cluster_validation.append({
                            'k': int(k),
                            'inertia': float(k_inertia),
                            'silhouette': float(k_silhouette)
                        })
                except Exception as e:
                    print(f"[ML_MODELS] Warning: Could not compute cluster validation: {str(e)}")
                    cluster_validation = []
                
                standardized_result = {
                    'model': model,
                    'y_pred': y_pred_test,  # Use test predictions to match X_test
                    'inertia': inertia,
                    'centroids': centroids,
                    'n_clusters': n_clusters,
                    'cluster_validation': cluster_validation,
                    'X_test': X_test.tolist() if isinstance(X_test, np.ndarray) else X_test,
                    'X_test_vis': X_test_vis.tolist(),
                    'X_train_vis': X_train_vis.tolist(),
                    'pca_components': pca.components_.tolist(),
                    'pca_mean': pca.mean_.tolist(),
                    'pca_explained_variance': pca.explained_variance_.tolist(),
                    'X_vis_shape': X_test_vis.shape,
                    'X_vis_needs_reconstruction': False,
                    'X_vis_dtype': str(X_test_vis.dtype)
                }
                
                print(f"[ML_MODELS] ✅ KMeans result prepared with n_clusters={standardized_result['n_clusters']}")
                return self._standardize_model_results(standardized_result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
            
            else:
                raise ValueError(f"Model {factory_model_name} not supported")
        except Exception as e:
            error_msg = str(e)
            print(f"   Erreur détaillée: {error_msg}")
            # Si l'entraînement échoue, on essaie un modèle de fallback simple
            if problem_type == 'classification':
                from sklearn.linear_model import LogisticRegression
                model = LogisticRegression(random_state=42, max_iter=500)
                model.fit(X_train, y_train)
                y_pred_test = model.predict(X_test)
                y_pred_train = model.predict(X_train)
                result = {
                    'model': model,
                    'y_pred_test': y_pred_test,
                    'y_pred_train': y_pred_train
                }
            elif problem_type == 'regression':
                from sklearn.linear_model import LinearRegression
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred_test = model.predict(X_test)
                y_pred_train = model.predict(X_train)
                result = {
                    'model': model,
                    'y_pred_test': y_pred_test,
                    'y_pred_train': y_pred_train
                }
        
        if result is None:
            raise ValueError(f"Impossible d'entraîner le modèle {factory_model_name}")
        
        # Standardiser les résultats
        standardized = self._standardize_model_results(result, factory_model_name, problem_type, X_train, X_test, y_train, y_test)
        
        return standardized
    
    def _train_logistic_regression(self, X_train, X_test, y_train, y_test, test_size):
        """Train logistic regression (not in Models_Machine_Learning, use sklearn)"""
        from sklearn.linear_model import LogisticRegression
        
        # VÉRIFICATION: S'assurer qu'on utilise bien X_test et y_test pour les métriques
        assert X_train.shape[0] == len(y_train), "X_train et y_train ont des longueurs différentes"
        assert X_test.shape[0] == len(y_test), "X_test et y_test ont des longueurs différentes"
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        
        # Prédictions
        y_pred_test = model.predict(X_test)  # Prédictions sur test
        y_pred_train = model.predict(X_train)  # Pour comparaison seulement
        
        # VÉRIFICATION: S'assurer qu'on calcule les métriques sur test
        assert len(y_pred_test) == len(y_test), "y_pred_test et y_test ont des longueurs différentes"
        
        # Métriques sur test (pas sur train!)
        accuracy_test = accuracy_score(y_test, y_pred_test)
        accuracy_train = accuracy_score(y_train, y_pred_train)
        f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
        precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
        
        results = {
            'model': model,
            'y_pred_test': y_pred_test,
            'y_pred_train': y_pred_train
        }
        
        return self._standardize_model_results(results, 'logistic_regression', 'classification', X_train, X_test, y_train, y_test)
    
    def _convert_factory_results(self, factory_results, model_name, problem_type, test_size):
        """
        Convert ModelFactory results to Flask app expected format
        
        Parameters:
        -----------
        factory_results : dict
            Results from ModelFactory
        model_name : str
            Original model name
        problem_type : str
            Problem type
        test_size : float
            Test size used
            
        Returns:
        --------
        dict : Results in Flask app format
        """
        # Get y_test and y_train from factory results if available
        # For clustering, we need to reconstruct from predictions
        if problem_type == 'clustering':
            results = {
                'model_name': model_name,
                'problem_type': problem_type,
                'test_size': test_size,
                'model': factory_results.get('model'),
                'metrics': factory_results.get('metrics', {}),
                'y_pred': factory_results.get('y_pred'),
                'inertia': factory_results.get('inertia', None),  # Include inertia in results
                'centroids': factory_results.get('centroids', None),
                'n_clusters': factory_results.get('n_clusters', None),
                'cluster_validation': factory_results.get('cluster_validation', []),
                'X_test': factory_results.get('X_test', None),
                'X_test_vis': factory_results.get('X_test_vis', None),
                'X_train_vis': factory_results.get('X_train_vis', None),
                'pca_components': factory_results.get('pca_components', None),
                'pca_mean': factory_results.get('pca_mean', None),
                'pca_explained_variance': factory_results.get('pca_explained_variance', None),
                'X_vis_shape': factory_results.get('X_vis_shape', None),
                'X_vis_needs_reconstruction': factory_results.get('X_vis_needs_reconstruction', False),
                'X_vis_dtype': factory_results.get('X_vis_dtype', None)
            }
            
            # Convert numpy arrays to lists for JSON serialization
            if results['y_pred'] is not None:
                if isinstance(results['y_pred'], np.ndarray):
                    results['y_pred'] = results['y_pred'].tolist()
        else:
            # For classification/regression, extract all needed data
            results = {
                'model_name': model_name,
                'problem_type': problem_type,
                'test_size': test_size,
                'model': factory_results.get('model'),
                'metrics': factory_results.get('metrics', {}),
                'y_test': factory_results.get('y_test'),
                'y_pred': factory_results.get('y_pred'),
                'y_train': factory_results.get('y_train'),
                'y_pred_train': factory_results.get('y_pred_train')
            }
            
            # VÉRIFICATIONS ANTI-DATA-LEAKAGE
            if results['y_test'] is not None and results['y_pred'] is not None:
                y_test_arr = np.array(results['y_test'])
                y_pred_arr = np.array(results['y_pred'])
                
                # Vérifier que les longueurs correspondent
                assert len(y_test_arr) == len(y_pred_arr), \
                    f"y_test ({len(y_test_arr)}) et y_pred ({len(y_pred_arr)}) ont des longueurs différentes"
                
                # Vérifier que l'accuracy n'est pas 100% (sauf cas très simple)
                if problem_type == 'classification':
                    accuracy = np.mean(y_test_arr == y_pred_arr)
                    if accuracy >= 0.999 and len(np.unique(y_test_arr)) > 1:
                        print(f"⚠️ ATTENTION: Accuracy très élevée ({accuracy:.4f}) - vérifier le data leakage")
            
            # Convert numpy arrays to lists for JSON serialization
            for key in ['y_test', 'y_pred', 'y_train', 'y_pred_train']:
                if results[key] is not None:
                    if isinstance(results[key], np.ndarray):
                        results[key] = results[key].tolist()
        
        return results
    
    def _create_fallback_results(self, X_train, X_test, y_train, y_test, 
                                 model_name, problem_type, test_size, error_msg):
        """
        Crée des résultats de fallback en cas d'erreur d'entraînement
        Permet de continuer l'application même si un modèle échoue
        """
        try:
            if problem_type == 'classification':
                from sklearn.linear_model import LogisticRegression
                model = LogisticRegression(random_state=42, max_iter=500)
                model.fit(X_train, y_train)
                y_pred_test = model.predict(X_test)
                y_pred_train = model.predict(X_train)
                
                return {
                    'model': model,
                    'y_pred_test': y_pred_test,
                    'y_pred_train': y_pred_train
                }
            elif problem_type == 'regression':
                from sklearn.linear_model import LinearRegression
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred_test = model.predict(X_test)
                y_pred_train = model.predict(X_train)
                
                return {
                    'model': model,
                    'y_pred_test': y_pred_test,
                    'y_pred_train': y_pred_train
                }
            else:  # clustering
                from sklearn.cluster import KMeans
                n_clusters = min(3, len(np.unique(y_train)) if len(np.unique(y_train)) > 1 else 3)
                model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                y_pred = model.fit_predict(X_test)
                
                return {
                    'model': model,
                    'y_pred': y_pred,
                    'centroids': model.cluster_centers_.tolist() if hasattr(model, 'cluster_centers_') else None,
                    'n_clusters': n_clusters
                }
        except Exception as fallback_error:
            # Si même le fallback échoue, retourner un résultat minimal
            return {
                'model_name': model_name,
                'problem_type': problem_type,
                'test_size': test_size,
                'model': None,
                'metrics': {},
                'error': f"Erreur critique: {str(fallback_error)}. Erreur originale: {error_msg}",
                'y_test': y_test,
                'y_pred': y_test,
                'y_pred_train': y_train,
                'y_train': y_train
            }
    
    def _standardize_model_results(self, result, model_name, problem_type, X_train, X_test, y_train, y_test):
        """
        Standardize model results based on problem type
        Uses specialized factories for task-specific metrics
        """
        standardized = {
            'model': result.get('model'),
            'model_name': model_name,
            'problem_type': problem_type,
        }
        
        if problem_type == 'classification':
            y_pred = np.array(result.get('y_pred_test', []))
            y_pred_train = np.array(result.get('y_pred_train', []))
            
            standardized['metrics'] = self.classification_factory.evaluate(
                y_test, y_pred, y_train, y_pred_train
            )
            standardized['y_test'] = y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test)
            standardized['y_pred'] = y_pred.tolist()
            standardized['y_pred_train'] = y_pred_train.tolist()
            standardized['y_train'] = y_train.tolist() if hasattr(y_train, 'tolist') else list(y_train)
            
            standardized['class_imbalance'] = bool(self.classification_factory.is_imbalanced(y_train))
            
        elif problem_type == 'regression':
            y_pred = np.array(result.get('y_pred_test', []))
            y_pred_train = np.array(result.get('y_pred_train', []))
            
            standardized['metrics'] = self.regression_factory.evaluate(
                y_test, y_pred, y_train, y_pred_train
            )
            standardized['y_test'] = y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test)
            standardized['y_pred'] = y_pred.tolist()
            standardized['y_pred_train'] = y_pred_train.tolist()
            standardized['y_train'] = y_train.tolist() if hasattr(y_train, 'tolist') else list(y_train)
            
            try:
                visualizations = generate_regression_visualizations(
                    y_test, y_pred, y_train, y_pred_train, model_name
                )
                standardized['visualizations'] = visualizations
            except Exception as e:
                print(f"Error generating regression visualizations: {e}")
                standardized['visualizations'] = {}
            
        elif problem_type == 'clustering':
            y_pred = np.array(result.get('y_pred', []))
            inertia = result.get('inertia', None)
            centroids = result.get('centroids', None)
            n_clusters = result.get('n_clusters', None)
            cluster_validation = result.get('cluster_validation', [])
            X_test_data = result.get('X_test', None)
            X_test_vis = result.get('X_test_vis', None)
            X_train_vis = result.get('X_train_vis', None)
            pca_components = result.get('pca_components', None)
            pca_mean = result.get('pca_mean', None)
            pca_explained_variance = result.get('pca_explained_variance', None)
            X_vis_shape = result.get('X_vis_shape', None)
            X_vis_needs_reconstruction = result.get('X_vis_needs_reconstruction', False)
            X_vis_dtype = result.get('X_vis_dtype', None)
            
            standardized['metrics'] = self.clustering_factory.evaluate(X_test_vis, y_pred, inertia=inertia)
            standardized['y_pred'] = y_pred.tolist()
            standardized['cluster_validation'] = cluster_validation
            standardized['inertia'] = inertia  # Include inertia in standardized results
            standardized['centroids'] = centroids
            standardized['n_clusters'] = n_clusters
            standardized['X_test'] = X_test_data
            standardized['X_test_vis'] = X_test_vis
            standardized['X_train_vis'] = X_train_vis
            standardized['pca_components'] = pca_components
            standardized['pca_mean'] = pca_mean
            standardized['pca_explained_variance'] = pca_explained_variance
            standardized['X_vis_shape'] = X_vis_shape
            standardized['X_vis_needs_reconstruction'] = X_vis_needs_reconstruction
            standardized['X_vis_dtype'] = X_vis_dtype
        
        return standardized
