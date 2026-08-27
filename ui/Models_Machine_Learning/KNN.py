
import pandas as pd
import sys
import os
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    unique_values = y.nunique()
    
    if unique_values < 10:
        return "classification"
    else:
        return "regression"


def train_knn(X_train, y_train, X_test, y_test, problem_type, n_neighbors=5):
    print(f"\nKNN - {n_neighbors} voisins")
    
    start_time = time.time()
   
    if problem_type == "classification":
        
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)
        
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        
        train_metric = accuracy_score(y_train, y_pred_train)
        test_metric = accuracy_score(y_test, y_pred_test)
        
        training_time = time.time() - start_time
        
        print(f"Accuracy (Train) : {train_metric:.2%}")
        print(f"Accuracy (Test)  : {test_metric:.2%}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_metric': train_metric,
            'test_metric': test_metric,
            'r2_train': None,
            'r2_test': None,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test
        }
    
    
    elif problem_type == "regression":
        
        model = KNeighborsRegressor(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)
        
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        
        train_metric = mean_squared_error(y_train, y_pred_train)
        test_metric = mean_squared_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        training_time = time.time() - start_time
        
        print(f"MSE (Train) : {train_metric:.2f}")
        print(f"MSE (Test)  : {test_metric:.2f}")
        print(f"R² (Train)  : {r2_train:.3f}")
        print(f"R² (Test)   : {r2_test:.3f}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_metric': train_metric,
            'test_metric': test_metric,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test
        }
    
    else:
        raise ValueError(f"Type de problème inconnu : {problem_type}")


def run_knn_model(file_path, target_column, n_neighbors=5, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR", test_size=0.2):
    print("Démarrage du pipeline KNN")
  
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
    

    print(f"\nEntraînement KNN avec {n_neighbors} voisins...")
    
    result = train_knn(X_train, y_train, X_test, y_test, problem_type, n_neighbors)
    
    
    if problem_type == "classification":
        print(f"Accuracy Train : {result['train_metric']:.2%}")
        print(f"Accuracy Test  : {result['test_metric']:.2%}")
    else:
        print(f"MSE Train : {result['train_metric']:.2f}")
        print(f"MSE Test  : {result['test_metric']:.2f}")
        print(f"R² Train  : {result['r2_train']:.3f}")
        print(f"R² Test   : {result['r2_test']:.3f}")
    
    print(f"Temps total : {result['training_time']:.2f}s")
    
    print("\nPipeline KNN terminé avec succès")
    
    return {
        'result': result,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': X.columns.tolist()
    }


if __name__ == "__main__":    
    print("Pour utiliser ce module, appelez la fonction run_knn_model()")



import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc



def plot_train_test_comparison(problem_type, train_metric, test_metric):
    plt.figure(figsize=(5,4))
    plt.bar(["Train", "Test"], [train_metric, test_metric])
    
    ylabel = "Accuracy" if problem_type == "classification" else "MSE"
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} Train vs Test (KNN)")
    plt.show()


def plot_confusion_matrix(y_test, y_pred):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion - KNN")
    plt.show()



def plot_roc_curve(model, X_test, y_test):
    if not hasattr(model, "predict_proba"):
        print("predict_proba non disponible pour ce modèle")
        return

    if len(np.unique(y_test)) != 2:
        print("ROC Curve uniquement pour classification binaire")
        return

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbe ROC - KNN")
    plt.legend()
    plt.show()


def plot_regression_predictions(y_test, y_pred):
    plt.figure(figsize=(6,5))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle='--'
    )
    plt.xlabel("Valeurs réelles")
    plt.ylabel("Valeurs prédites")
    plt.title("Prédictions vs Valeurs réelles (KNN Régression)")
    plt.show()



def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred

    plt.figure(figsize=(6,4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, linestyle='--')
    plt.xlabel("Valeurs prédites")
    plt.ylabel("Résidus")
    plt.title("Analyse des résidus - KNN")
    plt.show()



def plot_k_neighbors_effect(X_train, y_train, X_test, y_test, problem_type, k_range=range(1,21)):
    train_scores = []
    test_scores = []

    for k in k_range:
        if problem_type == "classification":
            from sklearn.neighbors import KNeighborsClassifier
            model = KNeighborsClassifier(n_neighbors=k)
            model.fit(X_train, y_train)
            train_scores.append(accuracy_score(y_train, model.predict(X_train)))
            test_scores.append(accuracy_score(y_test, model.predict(X_test)))
        else:
            from sklearn.neighbors import KNeighborsRegressor
            model = KNeighborsRegressor(n_neighbors=k)
            model.fit(X_train, y_train)
            train_scores.append(mean_squared_error(y_train, model.predict(X_train)))
            test_scores.append(mean_squared_error(y_test, model.predict(X_test)))

    plt.figure(figsize=(6,4))
    plt.plot(k_range, train_scores, label="Train")
    plt.plot(k_range, test_scores, label="Test")
    plt.xlabel("Nombre de voisins (K)")
    ylabel = "Accuracy" if problem_type == "classification" else "MSE"
    plt.ylabel(ylabel)
    plt.title("Impact du nombre de voisins (K)")
    plt.legend()
    plt.show()



def plot_all_knn_visualizations(output, X_train=None, y_train=None):
    result = output['result']
    problem_type = output['problem_type']
    X_test = output['X_test']
    y_test = output['y_test']

    plot_train_test_comparison(
        problem_type,
        result['train_metric'],
        result['test_metric']
    )

    if problem_type == "classification":
        plot_confusion_matrix(y_test, result['y_pred_test'])
        plot_roc_curve(result['model'], X_test, y_test)

    else:
        plot_regression_predictions(y_test, result['y_pred_test'])
        plot_residuals(y_test, result['y_pred_test'])

    
    if X_train is not None and y_train is not None:
        plot_k_neighbors_effect(
            X_train, y_train, X_test, y_test, problem_type
        )
