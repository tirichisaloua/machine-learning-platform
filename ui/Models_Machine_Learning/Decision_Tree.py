
import pandas as pd
import sys
import os
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, mean_squared_error, mean_absolute_error, r2_score,
    classification_report, precision_score, recall_score, f1_score, confusion_matrix
)
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    unique_values = y.nunique()
    
   
    if unique_values < 10:
        return "classification"
    else:
        return "regression"

def train_decision_tree(X_train, y_train, X_test, y_test, problem_type, max_depth=None, min_samples_split=2):
    print(f"\n{'='*50}")
    print(f"Decision Tree - max_depth={max_depth}")
    print(f"{'='*50}")
    
    start_time = time.time()
    
   
    if problem_type == "classification":
     
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
       
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        
        
        precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
        conf_matrix = confusion_matrix(y_test, y_pred_test)
        class_report = classification_report(y_test, y_pred_test, output_dict=True, zero_division=0)
        
        training_time = time.time() - start_time
        
        print(f"Accuracy (Train) : {train_accuracy:.2%}")
        print(f"Accuracy (Test)  : {test_accuracy:.2%}")
        print(f"Precision        : {precision:.2%}")
        print(f"Recall           : {recall:.2%}")
        print(f"F1-Score         : {f1:.2%}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'feature_importances': model.feature_importances_
        }
    
   
    elif problem_type == "regression":
       
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
       
        train_mse = mean_squared_error(y_train, y_pred_train)
        test_mse = mean_squared_error(y_test, y_pred_test)
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        training_time = time.time() - start_time
        
        print(f"MSE (Train) : {train_mse:.2f}")
        print(f"MSE (Test)  : {test_mse:.2f}")
        print(f"MAE (Train) : {train_mae:.2f}")
        print(f"MAE (Test)  : {test_mae:.2f}")
        print(f"R² (Train)  : {r2_train:.3f}")
        print(f"R² (Test)   : {r2_test:.3f}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_mse': train_mse,
            'test_mse': test_mse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'feature_importances': model.feature_importances_
        }
    
    else:
        raise ValueError(f"Type de problème inconnu : {problem_type}")


def run_decision_tree_model(file_path, target_column, max_depth=None, min_samples_split=2, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR", test_size=0.2):
    print("\n" + "="*70)
    print("Démarrage du pipeline décision tree")
    print("="*70)
    
    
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
    
    print(f"\nEntraînement Decision Tree (max_depth={max_depth})...")
    
    result = train_decision_tree(
        X_train, y_train, X_test, y_test, problem_type,
        max_depth=max_depth, min_samples_split=min_samples_split
    )
    
    print("\nRésultats Finaux.")
    
    if problem_type == "classification":
        print(f"Accuracy Train : {result['train_accuracy']:.2%}")
        print(f"Accuracy Test  : {result['test_accuracy']:.2%}")
        print(f"Precision      : {result['precision']:.2%}")
        print(f"Recall         : {result['recall']:.2%}")
        print(f"F1-Score       : {result['f1_score']:.2%}")
    else:
        print(f"MSE Train : {result['train_mse']:.2f}")
        print(f"MSE Test  : {result['test_mse']:.2f}")
        print(f"MAE Train : {result['train_mae']:.2f}")
        print(f"MAE Test  : {result['test_mae']:.2f}")
        print(f"R² Train  : {result['r2_train']:.3f}")
        print(f"R² Test   : {result['r2_test']:.3f}")
    
    print(f"Temps total : {result['training_time']:.2f}s")
    
    print("\nPipeline Décision Tree Terminé avec succès")
    
    return {
        'result': result,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': X.columns.tolist()
    }



if __name__ == "__main__":    
    print("Pour utiliser ce module, appelez la fonction run_decision_tree_model()")


def plot_decision_tree_structure(model, feature_names, class_names=None, max_depth=3):
    plt.figure(figsize=(18,8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        max_depth=max_depth
    )
    plt.title("Structure de l'arbre de décision")
    plt.show()



def plot_feature_importance(importances, feature_names):
    indices = np.argsort(importances)

    plt.figure(figsize=(6,5))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), np.array(feature_names)[indices])
    plt.xlabel("Importance")
    plt.title("Importance des variables")
    plt.show()



def plot_confusion_matrix(y_test, y_pred):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion")
    plt.show()



def plot_roc_curve(model, X_test, y_test):
    if len(np.unique(y_test)) != 2:
        print("ROC Curve disponible uniquement pour classification binaire")
        return

    y_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbe ROC - Decision Tree")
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
    plt.title("Prédictions vs Valeurs réelles (Régression)")
    plt.show()




def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred

    plt.figure(figsize=(6,4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, linestyle='--')
    plt.xlabel("Valeurs prédites")
    plt.ylabel("Résidus")
    plt.title("Analyse des résidus")
    plt.show()



def plot_depth_vs_accuracy(depths, train_scores, test_scores):
    plt.figure(figsize=(6,4))
    plt.plot(depths, train_scores, label="Train")
    plt.plot(depths, test_scores, label="Test")
    plt.xlabel("Profondeur de l'arbre")
    plt.ylabel("Score")
    plt.title("Overfitting - Profondeur vs Performance")
    plt.legend()
    plt.show()


def plot_all_decision_tree_visualizations(output, class_names=None):
    result = output['result']
    problem_type = output['problem_type']
    feature_names = output['feature_names']
    X_test = output['X_test']
    y_test = output['y_test']


    plot_decision_tree_structure(
        result['model'],
        feature_names,
        class_names=class_names
    )

    plot_feature_importance(
        result['feature_importances'],
        feature_names
    )

    if problem_type == "classification":
        plot_confusion_matrix(y_test, result['y_pred_test'])
        plot_roc_curve(result['model'], X_test, y_test)

    else:
        plot_regression_predictions(y_test, result['y_pred_test'])
        plot_residuals(y_test, result['y_pred_test'])
