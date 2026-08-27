"""
Module de préprocessing des données
Gère le nettoyage, l'encodage et la normalisation des données
Sans data leakage : fit() sur train, transform() sur test
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """
    Classe pour le preprocessing des données
    Évite le data leakage en séparant fit() et transform()
    """
    
    def __init__(self, missing_strategy='mean', encode_categorical=True, normalize=True, model_type=None, target_column=None):
        """
        Initialise le preprocessor
        
        Parameters:
        -----------
        missing_strategy : str
            Stratégie pour les valeurs manquantes ('mean', 'median', 'mode', 'drop')
        encode_categorical : bool
            Si True, encode les variables catégorielles
        normalize : bool
            Si True, normalise les variables numériques
        model_type : str, optional
            Type de modèle ('tree', 'linear', 'distance-based')
            Utilisé pour décider si la normalisation est nécessaire
        target_column : str, optional
            Nom de la colonne cible à exclure de la normalisation
            IMPORTANT: La cible ne doit JAMAIS être normalisée
        """
        self.missing_strategy = missing_strategy
        self.encode_categorical = encode_categorical
        self.normalize = normalize
        self.model_type = model_type or 'linear'
        self.target_column = target_column  # Added target_column parameter
        
        # Stockage des transformateurs
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.label_encoders = {}
        self.scaler = None
        self.numeric_cols = None
        self.categorical_cols = None
        self.numeric_cols_to_scale = None  # Track which numeric columns to scale (excluding target)
        self.is_fitted = False
    
    def should_normalize(self):
        """
        Détermine si la normalisation est nécessaire basée sur le type de modèle
        
        Returns:
        --------
        bool : True si normalisation nécessaire, False sinon
        """
        # Tree-based models don't need scaling
        tree_models = ['random_forest', 'decision_tree', 'gradient_boosting', 'xgboost']
        if any(tree_model in self.model_type.lower() for tree_model in tree_models):
            return False
        
        # Linear and distance-based models benefit from scaling
        return self.normalize
    
    def fit_transform_train(self, df_train):
        """
        Fit et transform sur les données d'entraînement
        À utiliser UNIQUEMENT sur les données d'entraînement
        
        Parameters:
        -----------
        df_train : pandas.DataFrame
            Dataset d'entraînement à préprocesser
            
        Returns:
        --------
        pandas.DataFrame : Dataset d'entraînement préprocessé
        """
        df_processed = df_train.copy()
        
        # Identifier les colonnes numériques et catégorielles
        self.numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
        
        # La cible ne doit JAMAIS être normalisée, peu importe le contexte
        self.numeric_cols_to_scale = [col for col in self.numeric_cols if col != self.target_column]
        
        # 1. Gestion des valeurs manquantes - FIT sur train uniquement
        if self.missing_strategy == 'drop':
            df_processed = df_processed.dropna()
        else:
            # Pour les colonnes numériques
            if len(self.numeric_cols) > 0:
                if self.missing_strategy == 'mean':
                    self.numeric_imputer = SimpleImputer(strategy='mean')
                elif self.missing_strategy == 'median':
                    self.numeric_imputer = SimpleImputer(strategy='median')
                elif self.missing_strategy == 'mode':
                    self.numeric_imputer = SimpleImputer(strategy='most_frequent')
                else:
                    self.numeric_imputer = SimpleImputer(strategy='mean')
                
                # FIT et TRANSFORM sur train
                df_processed[self.numeric_cols] = self.numeric_imputer.fit_transform(
                    df_processed[self.numeric_cols]
                )
            
            # Pour les colonnes catégorielles
            if len(self.categorical_cols) > 0:
                self.categorical_imputer = SimpleImputer(strategy='most_frequent')
                # FIT et TRANSFORM sur train
                df_processed[self.categorical_cols] = self.categorical_imputer.fit_transform(
                    df_processed[self.categorical_cols]
                )
        
        # 2. Encodage des variables catégorielles - FIT sur train uniquement
        if self.encode_categorical and len(self.categorical_cols) > 0:
            for col in self.categorical_cols:
                if col in df_processed.columns:
                    unique_count = df_train[col].nunique()
                    
                    if unique_count < 10:
                        # Label Encoding
                        le = LabelEncoder()
                        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                        self.label_encoders[col] = le
                    else:
                        # Pour les colonnes avec beaucoup de catégories, on garde les top 10
                        top_categories = df_train[col].value_counts().head(10).index.tolist()
                        df_processed[col] = df_processed[col].apply(
                            lambda x: x if x in top_categories else 'Other'
                        )
                        le = LabelEncoder()
                        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                        self.label_encoders[col] = le
        
        # 3. Normalisation - FIT sur train uniquement
        if self.should_normalize() and len(self.numeric_cols_to_scale) > 0:
            # Mettre à jour numeric_cols après encodage (si des colonnes ont changé)
            current_numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
            current_numeric_cols_to_scale = [col for col in current_numeric_cols if col != self.target_column]
            
            if len(current_numeric_cols_to_scale) > 0:
                self.scaler = StandardScaler()
                # FIT et TRANSFORM sur train - ONLY on non-target columns
                df_processed[current_numeric_cols_to_scale] = self.scaler.fit_transform(
                    df_processed[current_numeric_cols_to_scale]
                )
                # Log which columns are being scaled for debugging
                print(f"[PREPROCESSING] Scaling columns: {current_numeric_cols_to_scale}")
                print(f"[PREPROCESSING] Target column '{self.target_column}' is EXCLUDED from scaling")
        
        self.is_fitted = True
        return df_processed
    
    def transform_test(self, df_test):
        """
        Transform sur les données de test
        Utilise les paramètres appris sur les données d'entraînement
        À utiliser UNIQUEMENT sur les données de test
        
        Parameters:
        -----------
        df_test : pandas.DataFrame
            Dataset de test à préprocesser
            
        Returns:
        --------
        pandas.DataFrame : Dataset de test préprocessé
        """
        if not self.is_fitted:
            raise ValueError(
                "Le preprocessor doit être fit() sur les données d'entraînement avant transform() sur les données de test"
            )
        
        df_processed = df_test.copy()
        
        # 1. Gestion des valeurs manquantes - TRANSFORM seulement (utilise les paramètres de fit)
        if self.missing_strategy != 'drop':
            # Pour les colonnes numériques
            if self.numeric_imputer is not None and len(self.numeric_cols) > 0:
                existing_numeric_cols = [col for col in self.numeric_cols if col in df_processed.columns]
                if len(existing_numeric_cols) > 0:
                    df_processed[existing_numeric_cols] = self.numeric_imputer.transform(
                        df_processed[existing_numeric_cols]
                    )
            
            # Pour les colonnes catégorielles
            if self.categorical_imputer is not None and len(self.categorical_cols) > 0:
                existing_categorical_cols = [col for col in self.categorical_cols if col in df_processed.columns]
                if len(existing_categorical_cols) > 0:
                    df_processed[existing_categorical_cols] = self.categorical_imputer.transform(
                        df_processed[existing_categorical_cols]
                    )
        
        # 2. Encodage - TRANSFORM seulement (utilise les LabelEncoders de fit)
        if self.encode_categorical and len(self.label_encoders) > 0:
            for col, le in self.label_encoders.items():
                if col in df_processed.columns:
                    # Gérer les nouvelles valeurs non vues pendant le fit
                    try:
                        df_processed[col] = le.transform(df_processed[col].astype(str))
                    except ValueError:
                        # Si nouvelle valeur non vue, on utilise la valeur la plus fréquente ou 0
                        df_processed[col] = le.transform(
                            df_processed[col].astype(str).replace(
                                df_processed[col].astype(str).unique(),
                                le.classes_[0]
                            )
                        )
        
        # 3. Normalisation - TRANSFORM seulement (utilise le scaler de fit)
        if self.should_normalize() and self.scaler is not None and len(self.numeric_cols_to_scale) > 0:
            current_numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
            current_numeric_cols_to_scale = [col for col in current_numeric_cols if col != self.target_column]
            
            if len(current_numeric_cols_to_scale) > 0:
                # Only transform columns that were fitted (exclude target)
                df_processed[current_numeric_cols_to_scale] = self.scaler.transform(
                    df_processed[current_numeric_cols_to_scale]
                )
        
        return df_processed
    
    def preprocess(self, df, missing_strategy='mean', encode_categorical=True, normalize=True):
        """
        Méthode legacy pour compatibilité
        ATTENTION: Cette méthode applique fit_transform sur tout le dataset
        Utilisez fit_transform_train() et transform_test() pour éviter le data leakage
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataset à préprocesser
        missing_strategy : str
            Stratégie pour les valeurs manquantes
        encode_categorical : bool
            Si True, encode les variables catégorielles
        normalize : bool
            Si True, normalise les variables numériques
            
        Returns:
        --------
        pandas.DataFrame : Dataset préprocessé
        """
        # Pour compatibilité, on utilise fit_transform_train (équivalent à l'ancien comportement)
        self.missing_strategy = missing_strategy
        self.encode_categorical = encode_categorical
        self.normalize = normalize
        return self.fit_transform_train(df)
    
    def get_preprocessing_info(self, df):
        """Retourne des informations sur le preprocessing nécessaire"""
        info = {
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'total_missing': df.isnull().sum().sum()
        }
        return info
