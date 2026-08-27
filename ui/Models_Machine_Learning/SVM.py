
import pandas as pd
import sys
import os
from sklearn.svm import SVC, SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, mean_absolute_error, classification_report
from sklearn.preprocessing import StandardScaler
import time


sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    unique_values = y.nunique()
    
    
    if unique_values < 10:
        return "classification"
    else:
        return "regression"

def train_svm_kernels(X_train, y_train, X_test, y_test, problem_type, kernels=None):
    if kernels is None:
        kernels = ["linear", "poly", "rbf", "sigmoid"]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = []
    
    for kernel in kernels:
        try:
            print(f"\nSVM avec le noyau : {kernel.upper()}")
            
            start_time = time.time()
            
            if problem_type == "classification":
                model = SVC(kernel=kernel, random_state=42, C=1.0)
                metric_name = "Accuracy"
            else:
               
                if kernel == "rbf":
                    model = SVR(kernel=kernel, C=1.0, epsilon=0.01, gamma='scale')
                elif kernel == "linear":
                    model = SVR(kernel=kernel, C=1.0, epsilon=0.01)
                else:  # poly, sigmoid
                    model = SVR(kernel=kernel, C=1.0, epsilon=0.01, gamma='scale', degree=3)
                metric_name = "MSE"
            
            model.fit(X_train_scaled, y_train)
            
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            if problem_type == "classification":
                train_metric = accuracy_score(y_train, y_pred_train)
                test_metric = accuracy_score(y_test, y_pred_test)
                
                r2_train = None
                r2_test = None
                mae_train = None
                mae_test = None
            else:
                train_metric = mean_squared_error(y_train, y_pred_train)
                test_metric = mean_squared_error(y_test, y_pred_test)
                
                mae_train = mean_absolute_error(y_train, y_pred_train)
                mae_test = mean_absolute_error(y_test, y_pred_test)
                
                r2_train = r2_score(y_train, y_pred_train)
                r2_test = r2_score(y_test, y_pred_test)
            
            training_time = time.time() - start_time
            
            if problem_type == "classification":
                print(f"Accuracy (Train) : {train_metric:.2%}")
                print(f"Accuracy (Test)  : {test_metric:.2%}")
            else:
                print(f"MSE (Train) : {train_metric:.2f}")
                print(f"MSE (Test)  : {test_metric:.2f}")
                print(f"MAE (Train) : {mae_train:.2f}")
                print(f"MAE (Test)  : {mae_test:.2f}")
                print(f"R² (Train)  : {r2_train:.3f}")
                print(f"R² (Test)   : {r2_test:.3f}")
            
            print(f"Temps d'entraînement : {training_time:.2f}s")
            
            results.append({
                "kernel": kernel,
                "train_metric": train_metric,
                "test_metric": test_metric,
                "r2_train": r2_train,
                "r2_test": r2_test,
                "mae_train": mae_train,
                "mae_test": mae_test,
                "training_time": training_time,
                "y_pred_train": y_pred_train,
                "y_pred_test": y_pred_test,
                "model": model,
                "scaler": scaler
            })
            
        except Exception as e:
            print(f"Erreur avec le noyau {kernel}: {str(e)}")
            continue
    
    return results

def run_svm_model(file_path, target_column, kernels=None, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR", test_size=0.2):
    print("\nDémarrage du pipeline SVM")
    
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
    print(f"Type de problème détecté : {problem_type.upper()}")
    
    if problem_type == "classification":
        y = y.astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    print(f"\nDonnées d'entraînement : {X_train.shape[0]} échantillons")
    print(f"Données de test : {X_test.shape[0]} échantillons")
    
    print("\nEntraînement des modèles SVM")
    
    if kernels is None:
        kernels = ["linear", "poly", "rbf", "sigmoid"]
    
    print(f"Noyaux sélectionnés : {', '.join(kernels)}")
    
    results = train_svm_kernels(X_train, y_train, X_test, y_test, problem_type, kernels)
    
    if results:
        print("Résumé des résultats")
        
        for result in results:
            kernel = result["kernel"]
            train_metric = result["train_metric"]
            test_metric = result["test_metric"]
            training_time = result["training_time"]
            
            if problem_type == "classification":
                print(f"Noyau : {kernel:8s} | Accuracy Train : {train_metric:.2%} | "
                      f"Accuracy Test : {test_metric:.2%} | Temps : {training_time:.2f}s")
            else:
                r2_test = result["r2_test"]
                print(f"Noyau : {kernel:8s} | MSE Train : {train_metric:8.2f} | "
                      f"MSE Test : {test_metric:8.2f} | R² Test : {r2_test:.3f} | "
                      f"Temps : {training_time:.2f}s")
        
        if problem_type == "classification":
            best_result = max(results, key=lambda x: x['test_metric'])
        else:
            best_result = min(results, key=lambda x: x['test_metric'])
        
        print(f"\nMeilleur noyau : {best_result['kernel'].upper()}")
        
        if problem_type == "classification":
            print(f"   Accuracy Test : {best_result['test_metric']:.2%}")
        else:
            print(f"   MSE Test : {best_result['test_metric']:.2f}")
            print(f"   R² Test  : {best_result['r2_test']:.3f}")
    
    print("Pipeline SVM Terminé avec succès")
    
    return {
        'results': results,
        'best_result': best_result if results else None,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test
    }

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import numpy as np

def plot_confusion_matrix(y_true, y_pred, title="Matrice de confusion"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(title)
    plt.show()

def plot_roc_curve(y_true, y_score, title="Courbe ROC"):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()

def plot_regression_results(y_true, y_pred, title="Valeurs réelles vs Prédictions"):
    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--')
    plt.xlabel("Valeurs réelles")
    plt.ylabel("Prédictions")
    plt.title(title)
    plt.show()

def plot_residuals(y_true, y_pred, title="Histogramme des résidus"):
    residuals = y_true - y_pred
    sns.histplot(residuals, bins=30, kde=True)
    plt.title(title)
    plt.xlabel("Résidus (Erreur)")
    plt.show()

def plot_decision_boundary(X, y, model, title="Frontière de décision SVM"):
    if X.shape[1] != 2:
        print("La visualisation de la frontière de décision nécessite 2 features.")
        return
    
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3)
    sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=y, palette="Set1", edgecolor='k')
    
    if hasattr(model, "support_vectors_"):
        plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=100,
                    facecolors='none', edgecolors='k', label="Vecteurs support")
    plt.title(title)
    plt.legend()
    plt.show()

def visualize_svm_results(X_test, y_test, results, problem_type):
    for res in results:
        kernel = res["kernel"]
        model = res["model"]
        y_pred_test = res["y_pred_test"]
        
        print(f"\nVisualisations pour noyau : {kernel.upper()}")
        
        if problem_type == "classification":
            plot_confusion_matrix(y_test, y_pred_test, title=f"Matrice de confusion ({kernel})")
            
            if len(np.unique(y_test)) == 2:
                if hasattr(model, "decision_function"):
                    y_scores = model.decision_function(X_test)
                    plot_roc_curve(y_test, y_scores, title=f"Courbe ROC ({kernel})")
                else:
                    print("Pas de décision function pour ce modèle, pas de courbe ROC.")
            
            if X_test.shape[1] == 2:
                plot_decision_boundary(X_test, y_test, model, title=f"Frontière de décision ({kernel})")
        
        else:  
            plot_regression_results(y_test, y_pred_test, title=f"Régression : Réel vs Prédit ({kernel})")
            
            plot_residuals(y_test, y_pred_test, title=f"Histogramme des résidus ({kernel})")
