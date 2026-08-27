
import pandas as pd
import sys
import os
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


from preprocessing.data_preprocessing import load_data, preprocess_data


def detect_problem_type(y):
    unique_values = y.nunique()
 
    if unique_values < 10:
        return "classification"
    else:
        return "regression"

def train_neural_network(X_train, y_train, X_test, y_test, problem_type, hidden_layer_sizes=(100, 50), max_iter=2000):
    print(f"Neural Network - Architecture: {hidden_layer_sizes}")
    
    start_time = time.time()

    if problem_type == "classification":
       
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
        model.fit(X_train, y_train)
        
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
 
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        
        training_time = time.time() - start_time
        
        print(f"Accuracy (Train) : {train_accuracy:.2%}")
        print(f"Accuracy (Test)  : {test_accuracy:.2%}")
        print(f"Nombre d'itérations : {model.n_iter_}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'n_iter': model.n_iter_,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'loss_curve': model.loss_curve_ if hasattr(model, 'loss_curve_') else None
        }
    
  
    elif problem_type == "regression":
      
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            learning_rate='adaptive', 
            learning_rate_init=0.001,    
            alpha=0.0001,               
            tol=1e-6,                   
            n_iter_no_change=50         
        )
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
       
        train_mse = mean_squared_error(y_train, y_pred_train)
        test_mse = mean_squared_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        training_time = time.time() - start_time
        
        print(f"MSE (Train) : {train_mse:.2f}")
        print(f"MSE (Test)  : {test_mse:.2f}")
        print(f"R² (Train)  : {r2_train:.3f}")
        print(f"R² (Test)   : {r2_test:.3f}")
        print(f"Nombre d'itérations : {model.n_iter_}")
        print(f"Temps d'entraînement : {training_time:.2f}s")
        
        return {
            'model': model,
            'train_mse': train_mse,
            'test_mse': test_mse,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'n_iter': model.n_iter_,
            'training_time': training_time,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'loss_curve': model.loss_curve_ if hasattr(model, 'loss_curve_') else None
        }
    
    else:
        raise ValueError(f"Type de problème inconnu : {problem_type}")


def run_neural_network_model(file_path, target_column, hidden_layer_sizes=(100, 50), 
                             max_iter=2000, ordinal_mapping=None, scale=True,
                             handle_outliers_flag=True, outlier_method="IQR",
                             test_size=0.2):
    print("\nDémarrage du pipeline Neural Network")
    
 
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
    
   
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    

    print(f"\nEntraînement Neural Network (architecture: {hidden_layer_sizes})...")
    
    result = train_neural_network(
        X_train, y_train, X_test, y_test, problem_type,
        hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter
    )
    

    print("\nRésultats Finaux")
    
    if problem_type == "classification":
        print(f"Accuracy Train : {result['train_accuracy']:.2%}")
        print(f"Accuracy Test  : {result['test_accuracy']:.2%}")
    else:
        print(f"MSE Train : {result['train_mse']:.2f}")
        print(f"MSE Test  : {result['test_mse']:.2f}")
        print(f"R² Train  : {result['r2_train']:.3f}")
        print(f"R² Test   : {result['r2_test']:.3f}")
    
    print(f"Itérations : {result['n_iter']}")
    print(f"Temps total : {result['training_time']:.2f}s")
    
    print("\nPipeline Neural Network Terminé avec succès")
    
    return {
        'result': result,
        'problem_type': problem_type,
        'X_test': X_test,
        'y_test': y_test,
        'feature_names': X.columns.tolist()
    }


if __name__ == "__main__":
    print("Pour utiliser ce module, appelez la fonction run_neural_network_model()")


def plot_loss_curve(loss_curve):
    if loss_curve is None:
        print("Pas de loss_curve disponible")
        return

    plt.figure(figsize=(6,4))
    plt.plot(loss_curve)
    plt.xlabel("Itérations")
    plt.ylabel("Loss")
    plt.title("Courbe de perte (Training Loss)")
    plt.show()


def plot_accuracy_comparison(train_acc, test_acc):
    plt.figure(figsize=(5,4))
    plt.bar(["Train", "Test"], [train_acc, test_acc])
    plt.ylabel("Accuracy")
    plt.title("Accuracy Train vs Test")
    plt.show()


def plot_confusion_matrix(y_test, y_pred):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion - Neural Network")
    plt.show()


def plot_roc_curve(model, X_test, y_test):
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
    plt.title("Courbe ROC - Neural Network")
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
    plt.title("Analyse des résidus - Neural Network")
    plt.show()


def plot_prediction_probabilities(model, X_test):
    if not hasattr(model, "predict_proba"):
        print("predict_proba non disponible")
        return

    probs = model.predict_proba(X_test)
    max_probs = np.max(probs, axis=1)

    plt.figure(figsize=(6,4))
    plt.hist(max_probs, bins=20)
    plt.xlabel("Probabilité maximale")
    plt.ylabel("Fréquence")
    plt.title("Distribution des probabilités prédites")
    plt.show()


def plot_all_neural_network_visualizations(output):
    result = output['result']
    problem_type = output['problem_type']
    X_test = output['X_test']
    y_test = output['y_test']

   
    plot_loss_curve(result.get('loss_curve'))

 
    if problem_type == "classification":
        plot_accuracy_comparison(
            result['train_accuracy'],
            result['test_accuracy']
        )
        plot_confusion_matrix(y_test, result['y_pred_test'])
        plot_prediction_probabilities(result['model'], X_test)
        plot_roc_curve(result['model'], X_test, y_test)

 
    else:
        plot_regression_predictions(y_test, result['y_pred_test'])
        plot_residuals(y_test, result['y_pred_test'])
