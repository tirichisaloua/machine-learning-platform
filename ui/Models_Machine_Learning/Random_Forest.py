
import pandas as pd
import sys
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    unique_values = y.nunique()
    
    if unique_values < 10:
        return "classification"
    else:
        return "regression"

def train_random_forest(X_train, y_train, X_test, y_test, problem_type, n_estimators=100):
    print(f"\nRandom Forest - {n_estimators} arbres")
    
    start_time = time.time()
    
    
    if problem_type == "classification":
       
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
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
            'y_pred_test': y_pred_test,
            'feature_importances': model.feature_importances_
        }
    
   
    elif problem_type == "regression":
     
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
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
            'y_pred_test': y_pred_test,
            'feature_importances': model.feature_importances_
        }
    
    else:
        raise ValueError(f"Type de problème inconnu : {problem_type}")


def run_random_forest_model(file_path, target_column, n_estimators=100, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR", test_size=0.2):
    
    print("\nDémarrage du pipeline Random Forest")
    
  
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
    
    
    print(f"\nEntraînement Random Forest avec {n_estimators} arbres...")
    
    result = train_random_forest(X_train, y_train, X_test, y_test, problem_type, n_estimators)
    
    print("\nRésultats Finaux")
    
    if problem_type == "classification":
        print(f"Accuracy Train : {result['train_metric']:.2%}")
        print(f"Accuracy Test  : {result['test_metric']:.2%}")
    else:
        print(f"MSE Train : {result['train_metric']:.2f}")
        print(f"MSE Test  : {result['test_metric']:.2f}")
        print(f"R² Train  : {result['r2_train']:.3f}")
        print(f"R² Test   : {result['r2_test']:.3f}")
    
    print(f"Temps total : {result['training_time']:.2f}s")
    
    print("\nPipeline Random Forest Terminé avec succès")
    
    return {
        'result': result,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': X.columns.tolist()
    }



if __name__ == "__main__":
    print("ℹPour utiliser ce module, appelez la fonction run_random_forest_model()")

def visualize_random_forest_results(model, X_test, y_test, y_pred_test, feature_names, problem_type):
    print("\nVisualisations des résultats Random Forest")

    if problem_type == "classification":
    
        cm = confusion_matrix(y_test, y_pred_test)
        plt.figure(figsize=(6,5))
        ConfusionMatrixDisplay(cm).plot(cmap='Blues', ax=plt.gca())
        plt.title("Matrice de confusion")
        plt.show()

      
        cm_norm = confusion_matrix(y_test, y_pred_test, normalize='true')
        plt.figure(figsize=(6,5))
        ConfusionMatrixDisplay(cm_norm).plot(cmap='Blues', ax=plt.gca())
        plt.title("Matrice de confusion normalisée")
        plt.show()

        report = classification_report(y_test, y_pred_test, output_dict=True)
        df_report = pd.DataFrame(report).transpose()
        print("\nRapport de classification :")
        print(df_report)

        df_report[['precision', 'recall', 'f1-score']].iloc[:-3].plot(kind='bar', figsize=(8,5))
        plt.title("Precision / Recall / F1-score par classe")
        plt.ylabel("Score")
        plt.xticks(rotation=45)
        plt.show()

        plt.figure()
        plt.hist(y_test, alpha=0.5, bins=np.arange(int(y_test.nunique())+1)-0.5, label="Vraies classes")
        plt.hist(y_pred_test, alpha=0.5, bins=np.arange(int(y_test.nunique())+1)-0.5, label="Classes prédites")
        plt.legend()
        plt.title("Comparaison Vraies classes vs Classes prédites")
        plt.show()

     
        if hasattr(model, "predict_proba") and int(np.unique(y_test).shape[0]) == 2:
            y_proba = model.predict_proba(X_test)[:,1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
            plt.plot([0,1],[0,1],'--', color='gray')
            plt.title("Courbe ROC")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.show()

            precision, recall, _ = precision_recall_curve(y_test, y_proba)
            plt.figure()
            plt.plot(recall, precision)
            plt.title("Courbe Precision-Recall")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.show()

    else:  
    
        residus = y_test - y_pred_test
        plt.figure(figsize=(7,4))
        plt.hist(residus, bins=30, edgecolor='k')
        plt.title("Distribution des résidus (erreurs)")
        plt.xlabel("Erreur (y_true - y_pred)")
        plt.ylabel("Nombre d'échantillons")
        plt.show()

      
        plt.figure(figsize=(6,6))
        plt.scatter(y_test, y_pred_test, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel("Valeurs réelles")
        plt.ylabel("Valeurs prédites")
        plt.title("Valeurs réelles vs prédites")
        plt.show()

    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10,6))
    plt.title("Importances des features")
    plt.bar(range(len(importances)), importances[indices], align='center')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.show()
