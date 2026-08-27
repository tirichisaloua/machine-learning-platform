
import pandas as pd
import sys
import os
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, mean_absolute_error, r2_score
import numpy as np


sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
   
    unique_values = y.nunique()
    
    
    if unique_values < 10:
        return "classification"
    else:
        return "regression"


def regression_models(X_train, y_train, X_test, y_test, problem_type):
   
    if problem_type == "regression":
        
        print("\n" + "="*60)
        print("DEBUGGING REGRESSION MODELS")
        print("="*60)
        print(f"Total features available: {X_train.shape[1]}")
        print(f"Feature columns: {X_train.columns.tolist() if hasattr(X_train, 'columns') else 'N/A'}")
        
        X_train_simple = X_train.iloc[:, [0]] if hasattr(X_train, 'iloc') else X_train[:, [0]]
        X_test_simple = X_test.iloc[:, [0]] if hasattr(X_test, 'iloc') else X_test[:, [0]]
        
        model_simple = LinearRegression()
        model_simple.fit(X_train_simple, y_train)
        
        y_pred_train_simple = model_simple.predict(X_train_simple)
        y_pred_test_simple = model_simple.predict(X_test_simple)
        
        mse_train_simple = mean_squared_error(y_train, y_pred_train_simple)
        mse_test_simple = mean_squared_error(y_test, y_pred_test_simple)
        mae_test_simple = mean_absolute_error(y_test, y_pred_test_simple)
        r2_test_simple = r2_score(y_test, y_pred_test_simple)
        
        print("\nRégression Linéaire Simple (1 feature)")
        print(f"  X shape: {X_train_simple.shape}")
        print(f"  Coefficients: {model_simple.coef_}")
        print(f"  Intercept: {model_simple.intercept_}")
        print(f"  MSE (Train) : {mse_train_simple:.6f}")
        print(f"  MSE (Test)  : {mse_test_simple:.6f}")
        print(f"  MAE (Test)  : {mae_test_simple:.6f}")
        print(f"  R² (Test)   : {r2_test_simple:.6f}")
        
        

        model_multiple = LinearRegression()
        model_multiple.fit(X_train, y_train)
        
        y_pred_train_multiple = model_multiple.predict(X_train)
        y_pred_test_multiple = model_multiple.predict(X_test)
        
        mse_train_multiple = mean_squared_error(y_train, y_pred_train_multiple)
        mse_test_multiple = mean_squared_error(y_test, y_pred_test_multiple)
        mae_test_multiple = mean_absolute_error(y_test, y_pred_test_multiple)
        r2_test_multiple = r2_score(y_test, y_pred_test_multiple)
        
        print("\nRégression Linéaire Multiple (all features)")
        print(f"  X shape: {X_train.shape}")
        print(f"  Coefficients: {model_multiple.coef_}")
        print(f"  Intercept: {model_multiple.intercept_}")
        print(f"  MSE (Train) : {mse_train_multiple:.6f}")
        print(f"  MSE (Test)  : {mse_test_multiple:.6f}")
        print(f"  MAE (Test)  : {mae_test_multiple:.6f}")
        print(f"  R² (Test)   : {r2_test_multiple:.6f}")
        
        
        
        poly = PolynomialFeatures(degree=2)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        
        model_poly = LinearRegression()
        model_poly.fit(X_train_poly, y_train)
        
        y_pred_train_poly = model_poly.predict(X_train_poly)
        y_pred_test_poly = model_poly.predict(X_test_poly)
        
        mse_train_poly = mean_squared_error(y_train, y_pred_train_poly)
        mse_test_poly = mean_squared_error(y_test, y_pred_test_poly)
        mae_test_poly = mean_absolute_error(y_test, y_pred_test_poly)
        r2_test_poly = r2_score(y_test, y_pred_test_poly)
        
        print("\nRégression Polynomiale (degree=2)")
        print(f"  Original X shape: {X_train.shape}")
        print(f"  Expanded X shape: {X_train_poly.shape}")
        print(f"  Number of poly coefficients: {len(model_poly.coef_)}")
        print(f"  MSE (Train) : {mse_train_poly:.6f}")
        print(f"  MSE (Test)  : {mse_test_poly:.6f}")
        print(f"  MAE (Test)  : {mae_test_poly:.6f}")
        print(f"  R² (Test)   : {r2_test_poly:.6f}")
        print("="*60 + "\n")
        
     
        if abs(mse_test_simple - mse_test_multiple) < 0.0001:
            print("⚠️  WARNING: Simple and Multiple regression have IDENTICAL results!")
            print("   This suggests Simple regression is using ALL features instead of one.")
        else:
            print("✓ Models produce DIFFERENT results as expected.")
    
    

    elif problem_type == "classification":
        
      
        model_logistic = LogisticRegression(max_iter=1000)
        model_logistic.fit(X_train, y_train)
        
     
        y_pred_train_logistic = model_logistic.predict(X_train)
        y_pred_test_logistic = model_logistic.predict(X_test)
  
        acc_train_logistic = accuracy_score(y_train, y_pred_train_logistic)
        acc_test_logistic = accuracy_score(y_test, y_pred_test_logistic)
        
        print("\nRégression Logistique (Classification)")
        print(f"Accuracy (Train) : {acc_train_logistic:.2%}")
        print(f"Accuracy (Test)  : {acc_test_logistic:.2%}")
    
    else:
        print("Type de problème inconnu, aucun modèle entraîné.")


def run_regression_model(file_path, target_column, ordinal_mapping=None, scale=True, 
                         handle_outliers_flag=True, outlier_method="IQR"):
    
    print("\nDémarrage du pipeline de régression")
    
    
    print(f"\nChargement du fichier : {file_path}")
    df = preprocess_data(
        file_path, 
        ordinal_mapping=ordinal_mapping,
        scale=scale,
        handle_outliers_flag=handle_outliers_flag,
        outlier_method=outlier_method
    )
    
    print(f"Données prétraitées : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    
   
    if target_column not in df.columns:
        raise ValueError(f"La colonne cible '{target_column}' n'existe pas dans les données.")
    
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    print(f"\nColonne cible : {target_column}")
    print(f"Nombre de features : {X.shape[1]}")
    
    
    problem_type = detect_problem_type(y)
    print(f"🔍 Type de problème détecté : {problem_type.upper()}")
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nDonnées d'entraînement : {X_train.shape[0]} échantillons")
    print(f"Données de test : {X_test.shape[0]} échantillons")
    
  
    print("\nEntraînement des modèles")
    regression_models(X_train, y_train, X_test, y_test, problem_type)
    
    print("\nPipeline Terminé avec succès")


if __name__ == "__main__":
    print("ℹPour utiliser ce module, appelez la fonction run_regression_model()")

    
import matplotlib.pyplot as plt
import seaborn as sns

def plot_regression_results(y_test, y_pred_test, mse_values=None, model_names=None, X_test=None):
    residuals = y_test - y_pred_test
    
    plt.figure(figsize=(15, 12))
    

    plt.subplot(2, 2, 1)
    plt.scatter(y_test, y_pred_test, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Valeurs réelles")
    plt.ylabel("Valeurs prédites")
    plt.title("Prédictions vs Valeurs réelles")
    
 
    plt.subplot(2, 2, 2)
    plt.scatter(y_pred_test, residuals, alpha=0.6)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel("Valeurs prédites")
    plt.ylabel("Résidus")
    plt.title("Graphique des résidus")
    
   
    plt.subplot(2, 2, 3)
    sns.histplot(residuals, kde=True, bins=30)
    plt.title("Distribution des erreurs (résidus)")
    

    if X_test is not None and X_test.shape[1] == 1:
        plt.subplot(2, 2, 4)
        plt.scatter(X_test.iloc[:, 0], y_test, label='Données réelles', alpha=0.6)
        plt.scatter(X_test.iloc[:, 0], y_pred_test, color='r', label='Prédictions')
        plt.xlabel(X_test.columns[0])
        plt.ylabel("Target")
        plt.title("Régression sur 1 feature")
        plt.legend()
    else:
        plt.subplot(2, 2, 4)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
  
    if mse_values is not None and model_names is not None and len(mse_values) == len(model_names):
        plt.figure(figsize=(6,4))
        plt.bar(model_names, mse_values, color='skyblue')
        plt.ylabel("MSE (Test)")
        plt.title("Comparaison des modèles de régression")
        plt.show()
