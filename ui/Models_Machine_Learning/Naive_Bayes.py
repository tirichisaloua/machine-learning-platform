
import pandas as pd
import sys
import os
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time


sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from preprocessing.data_preprocessing import load_data, preprocess_data

def detect_problem_type(y):
    unique_values = y.nunique()
    
  
    if unique_values < 10:
        return "classification"
    else:
        return "regression"


def train_naive_bayes(X_train, y_train, X_test, y_test):
    print("\nNaive Bayes Gaussien")
    
    start_time = time.time()

    model = GaussianNB()
    model.fit(X_train, y_train)
    
 
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    
    training_time = time.time() - start_time
    
    print(f"Accuracy (Train) : {train_accuracy:.2%}")
    print(f"Accuracy (Test)  : {test_accuracy:.2%}")
    print(f"Temps d'entraînement : {training_time:.2f}s")
    

    report = classification_report(y_test, y_pred_test, output_dict=True)
    
    return {
        'model': model,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'training_time': training_time,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'classification_report': report
    }


def run_naive_bayes_model(file_path, target_column, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR", test_size=0.2):
    print("Démarrage du pipeline Naive Bayes")
    
    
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
    
    print(f"Colonne cible : {target_column}")
    print(f"Nombre de features : {X.shape[1]}")
    
    problem_type = detect_problem_type(y)
    print(f"Type de problème détecté : {problem_type.upper()}")
    
    if problem_type != "classification":
        raise ValueError("Naive Bayes ne fonctionne que pour les problèmes de classification!")
    
    y = y.astype(int)
    

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    print(f"Données d'entraînement : {X_train.shape[0]} échantillons")
    print(f"Données de test : {X_test.shape[0]} échantillons")
    print(f"Nombre de classes : {y.nunique()}")
    
  
    print("\nEntraînement Naive Bayes Gaussien...")
    
    result = train_naive_bayes(X_train, y_train, X_test, y_test)
    
   
    print("\nRésultats finaux")
    print(f"Accuracy Train : {result['train_accuracy']:.2%}")
    print(f"Accuracy Test  : {result['test_accuracy']:.2%}")
    print(f"Temps total : {result['training_time']:.2f}s")
    
    print("\nPipeline Naive Bayes Terminé avec succès.")
    
    return {
        'result': result,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': X.columns.tolist()
    }



if __name__ == "__main__":
    print("Pour utiliser ce module, appelez la fonction run_naive_bayes_model()")



import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve, classification_report

def visualize_naive_bayes_results(model, X_test, y_test, y_pred_test):
    print("\nVisualisations des résultats Naive Bayes")

   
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
    plt.hist(y_pred_test, bins=np.arange(y_test.nunique()+1)-0.5, rwidth=0.8)
    plt.title("Distribution des classes prédites")
    plt.xlabel("Classe")
    plt.ylabel("Nombre d'échantillons")
    plt.show()

    plt.figure()
    plt.hist(y_test, alpha=0.5, bins=np.arange(y_test.nunique()+1)-0.5, label="Vraies classes")
    plt.hist(y_pred_test, alpha=0.5, bins=np.arange(y_test.nunique()+1)-0.5, label="Classes prédites")
    plt.legend()
    plt.title("Comparaison Vraies classes vs Classes prédites")
    plt.show()

 
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
        max_proba = y_proba.max(axis=1)
        plt.figure()
        plt.hist(max_proba, bins=20)
        plt.title("Distribution des probabilités max des prédictions (confiance)")
        plt.xlabel("Probabilité max")
        plt.ylabel("Nombre d'échantillons")
        plt.show()

        if y_proba.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_test, y_proba[:,1])
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
            plt.plot([0,1],[0,1],'--', color='gray')
            plt.title("Courbe ROC")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.show()

            precision, recall, _ = precision_recall_curve(y_test, y_proba[:,1])
            plt.figure()
            plt.plot(recall, precision)
            plt.title("Courbe Precision-Recall")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.show()
