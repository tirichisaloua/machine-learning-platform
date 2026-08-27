"""
Application Flask pour l'analyse de données et l'apprentissage automatique
Projet pédagogique - Machine Learning avec scikit-learn
"""

from flask import Flask, render_template, request, redirect, url_for, session, send_file, jsonify, flash
import pandas as pd
import numpy as np
import os
import json
import joblib
import shutil
from io import BytesIO
import base64
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
import uuid
import tempfile
import time
import requests  
from flask_cors import CORS

from utils.preprocessing import DataPreprocessor
from utils.ml_models import MLModelTrainer
from utils.visualization import Visualizer
from utils.advanced_visualizations import AdvancedVisualizer
from utils.export_manager import ExportManager
from utils.model_recommender import ModelRecommender
from utils.json_visualization_data import VisualizationDataGenerator
from utils.json_sanitizer import sanitize_value
from utils.clustering_visualization import ClusteringVisualizer

from sklearn.datasets import load_iris, load_breast_cancer, fetch_california_housing
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app, supports_credentials=True, origins=["http://localhost:3000", "http://127.0.0.1:3000"])

app.secret_key = 'ml_app_secret_key_2024'  
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODELS_FOLDER'] = 'saved_models'
app.config['DATASET_FOLDER'] = 'temp_datasets'
app.config['MAX_DATASET_AGE'] = 3600 

app.json.default = lambda o: sanitize_value(o) if not isinstance(o, (str, int, bool, float, type(None))) else o


os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
os.makedirs(app.config['DATASET_FOLDER'], exist_ok=True)


def check_dependencies():
    """Vérifie que toutes les dépendances nécessaires sont installées"""
    missing_deps = []
    
    try:
      import openpyxl
    except ImportError:
        missing_deps.append("openpyxl (pour les fichiers Excel .xlsx)")
    
    try:
     import xlrd
    except ImportError:
        missing_deps.append("xlrd (pour les fichiers Excel .xls)")
    
    if missing_deps:
        print(" ATTENTION: Dépendances manquantes détectées:")
        for dep in missing_deps:
            print(f"   - {dep}")
        print("\n Pour installer les dépendances manquantes, exécutez:")
        print("   pip install -r requirements.txt")
        print("\n" + "="*60 + "\n")
    
    return len(missing_deps) == 0


check_dependencies()


preprocessor = DataPreprocessor()
trainer = MLModelTrainer()
visualizer = Visualizer()
advanced_visualizer = AdvancedVisualizer()
export_manager = ExportManager()
model_recommender = ModelRecommender()


def get_dataset_path(session_id):
    """Get the file path for storing dataset on server"""
    return os.path.join(app.config['DATASET_FOLDER'], f"{session_id}_dataset.pkl")

def get_processed_dataset_path(session_id):
    """Get the file path for storing processed dataset on server"""
    return os.path.join(app.config['DATASET_FOLDER'], f"{session_id}_processed_dataset.pkl")

def load_dataset_from_disk(session_id, processed=False):
    """Load dataset from server disk storage"""
    path = get_processed_dataset_path(session_id) if processed else get_dataset_path(session_id)
    if os.path.exists(path):
        try:
            return pd.read_pickle(path)
        except Exception as e:
            print(f"Erreur chargement dataset: {e}")
            return None
    return None

def save_dataset_to_disk(session_id, df, processed=False):
    """Save dataset to server disk storage instead of session"""
    path = get_processed_dataset_path(session_id) if processed else get_dataset_path(session_id)
    try:
        df.to_pickle(path)
        return True
    except Exception as e:
        print(f"Erreur sauvegarde dataset: {e}")
        return False

def cleanup_old_datasets():
    """Clean up datasets older than MAX_DATASET_AGE"""
    current_time = time.time()
    dataset_folder = app.config['DATASET_FOLDER']
    
    for filename in os.listdir(dataset_folder):
        filepath = os.path.join(dataset_folder, filename)
        if os.path.isfile(filepath):
            file_age = current_time - os.path.getmtime(filepath)
            if file_age > app.config['MAX_DATASET_AGE']:
                try:
                    os.remove(filepath)
                    print(f"Dataset ancien supprimé: {filename}")
                except Exception as e:
                    print(f"Erreur suppression dataset: {e}")

@app.before_request
def init_session_id():
    """Initialize a unique session ID for each user"""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())

@app.before_request
def cleanup_on_request():
    """Clean up old datasets periodically"""
    import random

    if random.random() < 0.1:
        cleanup_old_datasets()

@app.route("/")
def home():
    """API health check endpoint"""
    return jsonify({
        "status": "ok",
        "message": "ML API Server is running",
        "endpoints": {
            "upload": "/upload",
            "dataset": "/api/dataset",
            "preprocessing": "/api/preprocessing",
            "model_selection": "/api/model_selection",
            "train": "/api/train",
            "results": "/api/results",
            "visualization_data": "/api/visualization-data"
        }
    }), 200

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint for frontend to verify backend connectivity"""
    return jsonify({
        "status": "healthy",
        "message": "Flask backend is running",
        "cors_enabled": True,
        "version": "1.0.0"
    }), 200

@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Route pour l'importation du fichier CSV ou Excel depuis n'importe quel emplacement"""
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 400
        
        print(f"[FLASK] Upload request received - Method: {request.method}")
        print(f"[FLASK] Session ID: {session_id}")
        
        if request.method == "POST":
           
            if 'dataset' not in request.files:
                print("[FLASK]  Aucun fichier dans la requête")
                return jsonify({"success": False, "error": "Aucun fichier n'a été sélectionné."}), 400
            
            file = request.files['dataset']
            
          
            if file.filename == '':
                print("[FLASK]  Nom de fichier vide")
                return jsonify({"success": False, "error": "Veuillez sélectionner un fichier CSV ou Excel valide."}), 400
            
            if file:
                filename = file.filename.lower()
                print(f"[FLASK]  Fichier reçu: {file.filename}")
                
                try:
                   
                    file.seek(0)
                    
                
                    if filename.endswith('.csv'):
                        
                        df = pd.read_csv(file)
                        print(f"[FLASK]  CSV lu: {df.shape}")
                        
                    elif filename.endswith(('.xlsx', '.xls')):
                    
                        if filename.endswith('.xlsx'):
                            try:
                               import openpyxl
                            except ImportError:
                                error = (
                                    "La bibliothèque 'openpyxl' est requise pour lire les fichiers Excel .xlsx. "
                                    "Veuillez l'installer en exécutant : pip install openpyxl"
                                )
                                return jsonify({"success": False, "error": error}), 400
                        
                     
                        file.seek(0)
                       
                        try:
                            if filename.endswith('.xlsx'):
                                df = pd.read_excel(file, engine='openpyxl')
                            else: 
                                try:
                                    import xlrd
                                    df = pd.read_excel(file, engine='xlrd')
                                except ImportError:
                                    error = (
                                        "La bibliothèque 'xlrd' est requise pour lire les fichiers .xls. "
                                        "Veuillez l'installer en exécutant : pip install xlrd"
                                    )
                                    return jsonify({"success": False, "error": error}), 400
                            print(f"[FLASK]  Excel lu: {df.shape}")
                        except Exception as excel_error:
                            error = f"Erreur lors de la lecture du fichier Excel : {str(excel_error)}"
                            print(f"[FLASK]  {error}")
                            return jsonify({"success": False, "error": error}), 400
                    else:
                        error = "Format de fichier non supporté. Veuillez utiliser CSV ou Excel (.xlsx, .xls)."
                        print(f"[FLASK] {error}")
                        return jsonify({"success": False, "error": error}), 400
                    
                   
                    if df.empty:
                        error = "Le fichier importé est vide. Veuillez vérifier votre fichier."
                        print(f"[FLASK]  {error}")
                        return jsonify({"success": False, "error": error}), 400
                    
                   
                    dataset_path = get_dataset_path(session_id)
                    df.to_pickle(dataset_path)
                    session['filename'] = file.filename
                    
                    print(f"[FLASK] Dataset sauvegardé: {dataset_path}")
                    print(f"[FLASK] Returning JSON response")
                    return jsonify({
                        "success": True, 
                        "message": "Fichier uploadé avec succès",
                        "filename": file.filename,
                        "shape": list(df.shape),
                        "columns": df.columns.tolist()
                    }), 200
                    
                except pd.errors.EmptyDataError:
                    error = "Le fichier sélectionné est vide ou corrompu."
                    print(f"[FLASK] {error}")
                    return jsonify({"success": False, "error": error}), 400
                except pd.errors.ParserError as e:
                    error = f"Erreur lors de l'analyse du fichier : {str(e)}. Veuillez vérifier le format du fichier."
                    print(f"[FLASK]  {error}")
                    return jsonify({"success": False, "error": error}), 400
                except Exception as e:
                    error = f"Erreur lors du chargement du fichier : {str(e)}"
                    print(f"[FLASK]  {error}")
                    return jsonify({"success": False, "error": error}), 500
            else:
                error = "Veuillez sélectionner un fichier CSV ou Excel valide."
                print(f"[FLASK]  {error}")
                return jsonify({"success": False, "error": error}), 400
        
     
        return jsonify({"message": "Upload endpoint ready", "method": "POST"}), 200
        
    except Exception as e:
        error = f"Erreur serveur inattendue: {str(e)}"
        print(f"[FLASK]  {error}")
        return jsonify({"success": False, "error": error}), 500

@app.route("/api/sample-dataset", methods=["POST"])
def load_sample_dataset():
    """Load predefined sample datasets (Iris, Housing, Customers)"""
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 400
        
        data = request.get_json()
        dataset_name = data.get('dataset_name', '').lower()
        
        print(f"[FLASK] Loading sample dataset: {dataset_name}")
        
    
        if dataset_name == "iris":
            iris = load_iris()
            df = pd.DataFrame(iris.data, columns=iris.feature_names)
            df['target'] = iris.target
            df['target_name'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
            filename = "iris_dataset.csv"
            
        elif dataset_name == "housing":
            
            housing = fetch_california_housing()
            df = pd.DataFrame(housing.data, columns=housing.feature_names)
            df['target'] = housing.target
            filename = "housing_prices.csv"
            
        elif dataset_name == "customers":
            
            np.random.seed(42)
            n_customers = 200
            df = pd.DataFrame({
                'Customer_ID': range(1, n_customers + 1),
                'Age': np.random.randint(18, 80, n_customers),
                'Annual_Income': np.random.randint(20000, 150000, n_customers),
                'Purchase_Frequency': np.random.randint(1, 12, n_customers),
                'Average_Transaction_Value': np.random.uniform(10, 500, n_customers),
                'Customer_Lifetime_Value': np.random.uniform(100, 5000, n_customers),
                'Satisfaction_Score': np.random.uniform(1, 5, n_customers),
                'Days_Since_Last_Purchase': np.random.randint(1, 365, n_customers),
                'Product_Category_Preference': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports'], n_customers),
                'Is_Loyal_Customer': np.random.choice([0, 1], n_customers),
            })
            filename = "customer_data.csv"
            
        else:
            error = f"Unknown dataset: {dataset_name}"
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 400
        
        if df.empty:
            error = "Generated dataset is empty"
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 400
        
        dataset_path = get_dataset_path(session_id)
        df.to_pickle(dataset_path)
        session['filename'] = filename
        
        print(f"[FLASK]  Sample dataset loaded: {filename}, shape: {df.shape}")
        
        return jsonify({
            "success": True,
            "message": "Sample dataset loaded successfully",
            "filename": filename,
            "shape": list(df.shape),
            "columns": df.columns.tolist()
        }), 200
        
    except Exception as e:
        error = "Error loading sample dataset: {str(e)}"
        print(f"[FLASK] {error}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": error}), 500

@app.route("/api/upload-from-url", methods=["POST", "OPTIONS"])
def upload_from_url():
    """Load CSV file from a URL and process it like a regular upload"""
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 400
        
        data = request.get_json()
        url = data.get('url', '').strip()
        
        if not url:
            print("[FLASK]  No URL provided")
            return jsonify({"success": False, "error": "Please provide a valid URL"}), 400
        
        print(f"[FLASK]  Fetching CSV from URL: {url}")
        
        try:
           
            response = requests.get(url, timeout=30)
            response.raise_for_status() 
            
           
            filename = url.split('/')[-1]
            if not filename or '.' not in filename:
                filename = "imported_data.csv"
            
            print(f"[FLASK]  Filename from URL: {filename}")
            
          
            df = pd.read_csv(BytesIO(response.content))
            
            print(f"[FLASK]  CSV loaded from URL: {df.shape}")
            
            if df.empty:
                error = "The CSV file from the URL is empty"
                print(f"[FLASK]  {error}")
                return jsonify({"success": False, "error": error}), 400
            
            dataset_path = get_dataset_path(session_id)
            df.to_pickle(dataset_path)
            session['filename'] = filename
            
            print(f"[FLASK]  Dataset saved from URL: {dataset_path}")
            
            return jsonify({
                "success": True,
                "message": "File loaded from URL successfully",
                "filename": filename,
                "shape": list(df.shape),
                "columns": df.columns.tolist()
            }), 200
            
        except requests.exceptions.Timeout:
            error = "The request timed out. The URL may be unreachable or the file is too large."
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 408
            
        except requests.exceptions.ConnectionError:
            error = "Failed to connect to the URL. Please check the URL and your internet connection."
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 502
            
        except requests.exceptions.HTTPError as e:
            error = f"HTTP Error {response.status_code}: Unable to fetch the file from URL"
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 400
            
        except pd.errors.EmptyDataError:
            error = "The file from the URL is empty or corrupted."
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 400
            
        except pd.errors.ParserError as e:
            error = f"Error parsing the CSV file: {str(e)}. Please ensure the URL points to a valid CSV file."
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 400
            
        except Exception as e:
            error = f"Error loading file from URL: {str(e)}"
            print(f"[FLASK]  {error}")
            return jsonify({"success": False, "error": error}), 500
            
    except Exception as e:
        error = "Unexpected server error: {str(e)}"
        print(f"[FLASK]  {error}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": error}), 500

@app.route("/api/dataset", methods=["GET"])
def dataset_info():
    """API endpoint pour obtenir les informations sur le dataset"""
    try:
        session_id = session.get('session_id')
        
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 401
        
        df = load_dataset_from_disk(session_id)
        
        if df is None:
            return jsonify({"success": False, "error": "Aucun dataset chargé. Veuillez d'abord uploader un fichier."}), 404
        
        describe_dict = df.describe().to_dict()
        describe_dict = sanitize_value(describe_dict)
        
        info = {
            'success': True,
            'filename': session.get('filename', 'dataset.csv'),
            'shape': list(df.shape),
            'columns': df.columns.tolist(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'missing_values': df.isnull().sum().to_dict(),
            'head': df.head(10).to_dict('records'),
            'describe': describe_dict,
            'problem_type': session.get('problem_type'),
            'model_name': session.get('model_name'),
            'target_column': session.get('target_column'),
            'n_clusters': session.get('n_clusters'),  
        }
        
        info = sanitize_value(info)
        
        return jsonify(info), 200
        
    except Exception as e:
        error = f"Erreur lors de la lecture du dataset : {str(e)}"
        print(f"[FLASK] {error}")
        return jsonify({"success": False, "error": error}), 500

@app.route("/dataset", methods=["GET"])
def dataset_info_alias():
    """Alias endpoint for /api/dataset to maintain compatibility with React frontend"""
    return dataset_info()

@app.route("/api/preprocessing", methods=["GET", "POST"])
def preprocessing():
    """API endpoint pour le preprocessing des données"""
    try:
        session_id = session.get('session_id')
        
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 401
        
        df = load_dataset_from_disk(session_id)
        
        if df is None:
            return jsonify({"success": False, "error": "Aucun dataset chargé"}), 404
        
        if request.method == "POST":
            try:
             
                data = request.get_json() if request.is_json else request.form
                
                missing_strategy = data.get('missing_strategy', 'mean')
                encode_categorical = data.get('encode_categorical') in ['on', 'true', True]
                normalize = data.get('normalize') in ['on', 'true', True]
                
                print(f"[FLASK] Preprocessing params: strategy={missing_strategy}, encode={encode_categorical}, normalize={normalize}")
                
             
                processed_df = preprocessor.preprocess(
                    df.copy(),
                    missing_strategy=missing_strategy,
                    encode_categorical=encode_categorical,
                    normalize=normalize
                )
                
                save_dataset_to_disk(session_id, processed_df, processed=True)
                session['preprocessing_applied'] = True
                session['missing_strategy'] = missing_strategy
                session['encode_categorical'] = encode_categorical
                session['normalize'] = normalize

             
                session['preprocessing_params'] = {
                    'missing_strategy': missing_strategy,
                    'encode_categorical': encode_categorical,
                    'normalize': normalize
                }
                
                return jsonify({
                    "success": True,
                    "message": "Preprocessing appliqué avec succès",
                    "shape": list(processed_df.shape),
                    "columns": processed_df.columns.tolist()
                }), 200
                
            except Exception as e:
                error = f"Erreur lors du preprocessing : {str(e)}"
                print(f"[FLASK]  {error}")
                return jsonify({"success": False, "error": error}), 500
        
        
        return jsonify({
            "success": True,
            "dataset_shape": list(df.shape),
            "columns": df.columns.tolist(),
            "strategies": ["mean", "median", "drop", "ffill"]
        }), 200
        
    except Exception as e:
        error = f"Erreur serveur: {str(e)}"
        print(f"[FLASK]  {error}")
        return jsonify({"success": False, "error": error}), 500

@app.route("/api/model_selection", methods=["GET", "POST"])
def model_selection():
    """API endpoint pour la sélection du modèle"""
    try:
        session_id = session.get('session_id')
        
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 401
        
        if request.method == 'POST':
            try:
                data = request.get_json() if request.is_json else request.form
                
                problem_type = data.get('problem_type')
                model_name = data.get('model_name')
                
                if not problem_type or not model_name:
                    return jsonify({"success": False, "error": "problem_type et model_name sont requis"}), 400
                
                if problem_type == 'clustering':
                    target_column = None
                    n_clusters = data.get('n_clusters')
                    if n_clusters is not None:
                        try:
                            n_clusters = int(n_clusters)
                            if n_clusters < 2:
                                return jsonify({"success": False, "error": "Number of clusters must be at least 2"}), 400
                        except (ValueError, TypeError):
                            return jsonify({"success": False, "error": "Invalid n_clusters value"}), 400
                    else:
                        n_clusters = 3  
                else:
                    target_column = data.get('target_column')
                    n_clusters = None
                    if not target_column:
                        return jsonify({"success": False, "error": "Colonne cible requise pour ce type de problème"}), 400
                
                session['problem_type'] = problem_type
                session['model_name'] = model_name
                session['target_column'] = target_column
                session['n_clusters'] = n_clusters
                
                print(f"[FLASK] Model selected: {model_name}, problem: {problem_type}, target: {target_column}, n_clusters: {n_clusters}")
                
                return jsonify({
                    "success": True,
                    "message": "Modèle sélectionné avec succès",
                    "problem_type": problem_type,
                    "model_name": model_name,
                    "target_column": target_column,
                    "n_clusters": n_clusters
                }), 200
            
            except Exception as e:
                print(f"[FLASK]  Erreur sélection modèle: {e}")
                return jsonify({"success": False, "error": str(e)}), 500
        
        processed_df = load_dataset_from_disk(session_id, processed=True)
        if processed_df is not None:
            df = processed_df
        else:
            df = load_dataset_from_disk(session_id)
        
        if df is None:
            return jsonify({"success": False, "error": "Aucun dataset chargé"}), 404
        
        return jsonify({
            "success": True,
            "columns": df.columns.tolist(),
            "available_models": {
                "regression": ["Linear Regression", "Random Forest", "Gradient Boosting"],
                "classification": ["Logistic Regression", "Random Forest", "SVM", "KNN"],
                "clustering": ["K-Means", "DBSCAN", "Hierarchical"]
            }
        }), 200
        
    except Exception as e:
        error = f"Erreur serveur: {str(e)}"
        print(f"[FLASK]  {error}")
        return jsonify({"success": False, "error": error}), 500

@app.route("/api/train", methods=["POST"])
def train_model():
    """API endpoint pour l'entraînement du modèle"""
    try:
        session_id = session.get('session_id')
        
        if 'problem_type' not in session:
            return jsonify({"success": False, "error": "Aucun modèle sélectionné"}), 400
        
        
        processed_df = load_dataset_from_disk(session_id, processed=True)
        if processed_df is not None:
            df = processed_df
        else:
            df = load_dataset_from_disk(session_id)
        
        if df is None:
            return jsonify({"success": False, "error": "Aucun dataset chargé"}), 404
        
        problem_type = session['problem_type']
        model_name = session['model_name']
        target_column = session.get('target_column')
        
        try:
            data = request.get_json() if request.is_json else request.form
            
            
            raw_df = load_dataset_from_disk(session_id)
            
            if raw_df is None:
                return jsonify({"success": False, "error": "Aucun dataset brut trouvé pour l'entraînement"}), 400
            
            if problem_type == 'clustering':
                X = raw_df.copy()
                y = None
            else:
                X = raw_df.drop(columns=[target_column])
                y = raw_df[target_column]
            
       
            preprocess_params = {
                'missing_strategy': session.get('missing_strategy', 'mean'),
                'encode_categorical': session.get('encode_categorical', True),
                'normalize': session.get('normalize', True)
            }
            
           
            test_size = float(data.get('test_size', 0.2))
            
            n_clusters = None
            if problem_type == 'clustering':
                n_clusters = int(data.get('n_clusters', 3)) 
                print(f"[FLASK] 🔵 Training clustering model with n_clusters={n_clusters}")
            
        
            trainer = MLModelTrainer()
            
            print(f"[FLASK]  Starting model training: {model_name}")
            results = trainer.train_model(
                X=X,
                y=y,
                model_name=model_name,
                problem_type=problem_type,
                test_size=test_size,
                preprocess_params=preprocess_params,
                n_clusters=n_clusters
            )

            print(f"[FLASK] Training completed successfully")
           
            if 'model' not in results:
                return jsonify({"success": False, "error": "Model not found in training results"}), 500
            
            model = results.pop('model')
            model_filename = f"model_{session.get('model_name', 'default')}_{session_id}.joblib"
            model_path = os.path.join(app.config['MODELS_FOLDER'], model_filename)
            joblib.dump(model, model_path)
            
            results['model_path'] = model_path
            results_filename = f"results_{session_id}_{int(time.time())}.json"
            results_path = os.path.join(app.config['DATASET_FOLDER'], results_filename)
            with open(results_path, 'w') as f:
                json.dump(results, f, default=str)
            
            session['model_results_file'] = results_filename
            session['trained_model'] = True
        
            visualizations = {}
            explanations = {}
            try:
                if os.path.exists(model_path):
                    visualizations = generate_visualizations_base64(results, model_path, session_id)
                    explanations = generate_explanations(results)
                    print(f"[FLASK] Generated {len(visualizations)} visualizations after training")
                    
                    problem_type = session.get('problem_type', 'regression')
                    print(f"[FLASK] Problem type: {problem_type}")
                    
                    
                    if problem_type == 'clustering':
                      
                        print(f"[FLASK]  Generating JSON visualization data for clustering...")
                        try:
                            from utils.json_visualization_data import VisualizationDataGenerator
                            
                            X_test_data = results.get('X_test', None)
                            print(f"[FLASK] X_test available from results: {X_test_data is not None}")
                            if X_test_data is not None:
                                if isinstance(X_test_data, list):
                                    print(f"[FLASK]  X_test is a list with {len(X_test_data)} samples and {len(X_test_data[0]) if X_test_data else 0} features")
                                else:
                                    print(f"[FLASK]  X_test shape: {np.array(X_test_data).shape if isinstance(X_test_data, list) else X_test_data.shape}")
                            else:
                                print(f"[FLASK]  WARNING: X_test is None - clustering visualizations will be empty")
                            
                            json_viz_data = VisualizationDataGenerator.generate_clustering_data(results, X_test_data)
                            print(f"[FLASK] Generated JSON visualization data with keys: {list(json_viz_data.keys())}")
                            
                            
                            visualizations.update(json_viz_data)
                        except Exception as e:
                            print(f"[FLASK]  Error generating JSON clustering visualizations: {str(e)}")
                            import traceback
                            traceback.print_exc()
                       
            except Exception as e:
                print(f"[FLASK] Error generating visualizations: {str(e)}")
                import traceback
                traceback.print_exc()
            
            return jsonify({
                "success": True,
                "message": "Modèle entraîné avec succès",
                "results": results,
                "visualizations": visualizations,
                "explanation": explanations
            }), 200
        
        except Exception as e:
            print(f"[FLASK]  Erreur lors de l'entraînement: {str(e)}")
            return jsonify({"success": False, "error": str(e)}), 500
    
    except Exception as e:
        error = f"Erreur serveur: {str(e)}"
        print(f"[FLASK]  {error}")
        return jsonify({"success": False, "error": error}), 500


def load_model_results(session_id):
    """Load model results from server disk storage using session_id"""
    dataset_folder = app.config['DATASET_FOLDER']
    
  
    results_files = []
    for filename in os.listdir(dataset_folder):
        if filename.startswith(f"results_{session_id}") and filename.endswith('.json'):
            filepath = os.path.join(dataset_folder, filename)
            results_files.append((filepath, os.path.getmtime(filepath)))
    

    if results_files:
        results_path = max(results_files, key=lambda x: x[1])[0]
        try:
            with open(results_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Erreur chargement résultats: {e}")
            return None
    
    results_file = session.get('model_results_file')
    if results_file:
        results_path = os.path.join(dataset_folder, results_file)
        if os.path.exists(results_path):
            try:
                with open(results_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Erreur chargement résultats: {e}")
    
    return None

@app.route("/api/results", methods=["GET"])
def get_results():
    """Get training results"""
    try:
        session_id = session.get('session_id')
        
        if not session_id:
            return jsonify({"success": False, "error": "Session non initialisée"}), 401
        
        results = load_model_results(session_id)
        
        if not results:
            return jsonify({"success": False, "error": "Aucun résultat disponible"}), 404
        
        if 'metrics' in results and isinstance(results['metrics'], dict):
            for key, value in results['metrics'].items():
                if key not in results:  
                    results[key] = value
            print(f"[FLASK]  Flattened metrics: {list(results['metrics'].keys())}")
        
        visualizations = {}
        problem_type = results.get('problem_type')
        model_path = results.get('model_path')
        
        if model_path and os.path.exists(model_path):
            visualizations = generate_visualizations_base64(results, model_path, session_id)
            print(f"[FLASK] Generated {len(visualizations)} base64 visualizations")
        
        if problem_type == 'clustering':
            print(f"[FLASK]  Generating JSON visualization data for clustering...")
            try:
                from utils.json_visualization_data import VisualizationDataGenerator
                
                X_test_data = results.get('X_test', None)
                print(f"[FLASK]  X_test available from results: {X_test_data is not None}")
                if X_test_data is not None:
                    print(f"[FLASK]  X_test shape: {np.array(X_test_data).shape if isinstance(X_test_data, list) else X_test_data.shape}")
                
                json_viz_data = VisualizationDataGenerator.generate_clustering_data(results, X_test_data)
                print(f"[FLASK]  Generated JSON visualization data with keys: {list(json_viz_data.keys())}")
                
               
                visualizations.update(json_viz_data)
            except Exception as e:
                print(f"[FLASK]  Error generating JSON clustering visualizations: {str(e)}")
                import traceback
                traceback.print_exc()
        
        return jsonify({
            "success": True,
            "results": results,
            "visualizations": visualizations,
            "explanation": {} 
        }), 200
        
    except Exception as e:
        print(f"[FLASK] Erreur affichage résultats: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/save_model", methods=["POST"])
def save_model():
    """Sauvegarder le modèle entraîné"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'Aucun modèle entraîné'})
    
    try:
        results = load_model_results(session.get('session_id'))
        model_path = results.get('model_path')
        
        if model_path and os.path.exists(model_path):
            filename = request.form.get('filename', 'model.joblib')
            new_filepath = os.path.join(app.config['MODELS_FOLDER'], filename)
            
           
            shutil.copy(model_path, new_filepath)
            return jsonify({'success': True, 'message': f'Modèle sauvegardé : {filename}'})
        else:
            return jsonify({'success': False, 'error': 'Modèle non disponible'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route("/export_csv", methods=["POST"])
def export_csv():
    """Exporte les résultats en CSV"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'Aucun résultat disponible'})
    
    try:
        results = load_model_results(session.get('session_id'))
        filepath = export_manager.export_results_csv(results)
        return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route("/export_excel", methods=["POST"])
def export_excel():
    """Exporte les résultats en Excel"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'Aucun résultat disponible'})
    
    try:
        results = load_model_results(session.get('session_id'))
        filepath = export_manager.export_results_excel(results)
        return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route("/export_charts", methods=["POST"])
def export_charts():
    """Export training visualizations as PNG files in a ZIP archive"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'No training results available'}), 400
    
    try:
        session_id = session.get('session_id')
        results = load_model_results(session_id)
        
        if not results:
            return jsonify({'success': False, 'error': 'No training results found'}), 400
        
        print(f"[FLASK]  Generating charts export for session {session_id}")
    
        import tempfile
        import zipfile
        
        temp_dir = tempfile.mkdtemp()
        zip_path = os.path.join(temp_dir, 'charts.zip')
        
        try:
           
            model_path = results.get('model_path')
            if not model_path or not os.path.exists(model_path):
                print("[FLASK]  Model path not found, using base visualizations")
                model_path = None
            
            problem_type = results.get('problem_type', '')
            y_test = results.get('y_test') or results.get('y_test_true')
            y_pred = results.get('y_pred') or results.get('y_pred_test')
            
            with zipfile.ZipFile(zip_path, 'w') as zf:
                chart_count = 0
                
                if problem_type in ['classification', 'binary_classification'] and y_test is not None and y_pred is not None:
                    try:
                        from sklearn.metrics import confusion_matrix
                        y_test_arr = np.array(y_test) if isinstance(y_test, list) else y_test
                        y_pred_arr = np.array(y_pred) if isinstance(y_pred, list) else y_pred
                        
                        cm = confusion_matrix(y_test_arr, y_pred_arr)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_title('Confusion Matrix')
                        ax.set_ylabel('True Label')
                        ax.set_xlabel('Predicted Label')
                        
                        chart_path = os.path.join(temp_dir, 'confusion_matrix.png')
                        fig.savefig(chart_path, format='png', bbox_inches='tight', dpi=100)
                        plt.close(fig)
                        zf.write(chart_path, 'confusion_matrix.png')
                        chart_count += 1
                        print("[FLASK]  Added confusion matrix to ZIP")
                    except Exception as e:
                        print(f"[FLASK]  Error generating confusion matrix: {e}")
                
              
                try:
                    metrics = results.get('metrics', {})
                    if metrics:
                        plot_labels = []
                        plot_values = []
                        
                        for metric_key in ['accuracy_test', 'accuracy', 'precision', 'recall', 'f1_score_test', 'f1_score']:
                            if metric_key in metrics and metrics[metric_key] is not None:
                                label = metric_key.replace('_test', '').replace('_', ' ').title()
                                plot_labels.append(label)
                                plot_values.append(float(metrics[metric_key]))
                        
                        if plot_values:
                            fig, ax = plt.subplots(figsize=(10, 6))
                            colors = ['#6366f1', '#06b6d4', '#10b981', '#8b5cf6', '#f59e0b', '#ef4444']
                            ax.bar(plot_labels, plot_values, color=colors[:len(plot_values)])
                            ax.set_ylabel('Score')
                            ax.set_title('Metrics Comparison')
                            ax.set_ylim(0, 1)
                            
                            for i, v in enumerate(plot_values):
                                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
                            
                            chart_path = os.path.join(temp_dir, 'metrics_comparison.png')
                            fig.savefig(chart_path, format='png', bbox_inches='tight', dpi=100)
                            plt.close(fig)
                            zf.write(chart_path, 'metrics_comparison.png')
                            chart_count += 1
                            print("[FLASK]  Added metrics comparison to ZIP")
                except Exception as e:
                    print(f"[FLASK]  Error generating metrics chart: {e}")
                
              
                try:
                    history = results.get('history', {})
                    if isinstance(history, dict) and history:
                        for key, values in history.items():
                            if isinstance(values, (list, np.ndarray)) and len(values) > 0:
                                fig, ax = plt.subplots(figsize=(10, 6))
                                ax.plot(values, marker='o', linewidth=2, markersize=4)
                                ax.set_title(f'{key.replace("_", " ").title()} Over Epochs')
                                ax.set_xlabel('Epoch')
                                ax.set_ylabel(key.replace('_', ' ').title())
                                ax.grid(True, alpha=0.3)
                                
                                safe_key = key.replace('/', '_').replace('_', '_')
                                chart_path = os.path.join(temp_dir, f'{safe_key}_history.png')
                                fig.savefig(chart_path, format='png', bbox_inches='tight', dpi=100)
                                plt.close(fig)
                                zf.write(chart_path, f'{safe_key}_history.png')
                                chart_count += 1
                except Exception as e:
                    print(f"[FLASK]  Error generating history charts: {e}")
            
            print(f"[FLASK]  Generated {chart_count} charts in ZIP file")
            
       
            return send_file(
                zip_path,
                mimetype='application/zip',
                as_attachment=True,
                download_name='model_charts.zip'
            )
        
        except Exception as e:
            print(f"[FLASK] Error creating charts ZIP: {e}")
            return jsonify({'success': False, 'error': str(e)}), 500
    
    except Exception as e:
        print(f"[FLASK] Error exporting charts: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route("/export_pdf", methods=["POST"])
def export_pdf():
    """Exporte un rapport PDF complet"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'Aucun résultat disponible'})
    
    try:
        results = load_model_results(session.get('session_id'))
        
        
        viz_images = visualizer.create_visualizations(results)
    
        try:
            model_name = results.get('model_name', '')
            session_id = session['session_id']
            raw_df = load_dataset_from_disk(session_id)
            
            target_column = session.get('target_column')
            if target_column and target_column in raw_df.columns and raw_df is not None:
                X = raw_df.drop(columns=[target_column])
                from sklearn.model_selection import train_test_split
                from sklearn.preprocessing import LabelEncoder 
                y = raw_df[target_column]
                
                
                if not isinstance(y, (np.ndarray, pd.Series)):
                    try:
                        le = LabelEncoder()
                        y = le.fit_transform(y)
                    except Exception as le_err:
                        print(f"Warning: Could not label encode target column for advanced viz: {le_err}")
                        
                _, X_test, _, _ = train_test_split(
                    X, y, test_size=results.get('test_size', 0.2), random_state=42
                )
                if trainer.preprocessor:
                  
                    if not isinstance(X_test, pd.DataFrame):
                        X_test = pd.DataFrame(X_test, columns=X.columns)
                    
                    X_test_processed = trainer.preprocessor.transform_test(X_test.copy())
                    feature_names = X.columns.tolist()
                    advanced_viz = advanced_visualizer.create_model_specific_visualizations(
                        results, model_name,
                        X_test=X_test_processed.values if hasattr(X_test_processed, 'values') else X_test_processed,
                        feature_names=feature_names
                    )
                    viz_images.update(advanced_viz)
        except Exception as e:
            print(f" Erreur visualisations avancées pour PDF: {e}")
        
       
        dataset_info = {
            'filename': session.get('filename', 'dataset.csv'),
            'shape': raw_df.shape if raw_df is not None else None
        }
        
        filepath = export_manager.export_pdf_report(results, viz_images, dataset_info)
        if filepath:
            return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))
        else:
            return jsonify({'success': False, 'error': 'Erreur lors de la génération du PDF. Installez reportlab: pip install reportlab'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route("/export_model_pkl", methods=["POST"])
def export_model_pkl():
    """Exporte le modèle en .pkl"""
    if 'model_results_file' not in session:
        return jsonify({'success': False, 'error': 'Aucun modèle disponible'})
    
    try:
        results = load_model_results(session.get('session_id'))
        model_path = results.get('model_path')
        
        if model_path and os.path.exists(model_path):
           
            model = joblib.load(model_path)
            model_name = results.get('model_name', 'model')
            
            
            filepath = export_manager.export_model(model, model_name)
            return send_file(filepath, as_attachment=True, download_name=os.path.basename(filepath))
        else:
            return jsonify({'success': False, 'error': 'Modèle non disponible'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route("/api/reset", methods=["POST"])
def reset():
    """API endpoint pour réinitialiser la session"""
    try:
        session_id = session.get('session_id')
        if session_id:
            dataset_path = get_dataset_path(session_id)
            processed_path = get_processed_dataset_path(session_id)
            results_file = session.get('model_results_file')
            results_path = os.path.join(app.config['DATASET_FOLDER'], results_file) if results_file else None
            
            try:
                if os.path.exists(dataset_path):
                    os.remove(dataset_path)
                if os.path.exists(processed_path):
                    os.remove(processed_path)
                if results_path and os.path.exists(results_path):
                    os.remove(results_path)
            except Exception as e:
                print(f"[FLASK]  Erreur suppression fichiers: {e}")
        
        session.clear()
        
        return jsonify({"success": True, "message": "Session réinitialisée"}), 200
    
    except Exception as e:
        error = f"Erreur réinitialisation: {str(e)}"
        print(f"[FLASK] {error}")
        return jsonify({"success": False, "error": error}), 500


def generate_visualizations_base64(results, model_path, session_id):
    """Generate matplotlib visualizations and encode them as base64 PNG images for all problem types"""
    visualizations = {}
    
    try:
      
        if not os.path.exists(model_path):
            print(f"[FLASK] Model path not found: {model_path}")
            return visualizations
        
        model = joblib.load(model_path)
        problem_type = results.get('problem_type', '')
        
        print(f"[FLASK] Starting visualization generation for problem_type: {problem_type}")
        print(f"[FLASK] Available results keys: {list(results.keys())}")
      
        y_test = results.get('y_test') or results.get('y_test_true') or results.get('y_true_test')
        y_pred = results.get('y_pred') or results.get('y_pred_test') or results.get('y_test_pred')
        
        
        if isinstance(y_test, list):
            y_test = np.array(y_test)
        if isinstance(y_pred, list):
            y_pred = np.array(y_pred)
        
       
        if y_test is None or y_pred is None:
            print(f"[FLASK]  No y_test or y_pred found in results. Available keys: {results.keys()}")
            return visualizations
     
        if problem_type in ['classification', 'binary_classification']:
           
            try:
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_title('Confusion Matrix')
                ax.set_ylabel('True Label')
                ax.set_xlabel('Predicted Label')
                
                
                img_buffer = BytesIO()
                fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                img_buffer.seek(0)
                img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                visualizations['confusion_matrix'] = img_base64
                plt.close(fig)
                print("[FLASK]Confusion matrix visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating confusion matrix: {str(e)}")
            
     
            try:
                metrics = results.get('metrics', {})
                if metrics:
                    metric_names = ['accuracy', 'accuracy_test', 'precision', 'recall', 'f1_score', 'f1_score_test', 'f1_weighted', 'f1_weighted_test']
                    metric_labels = ['Accuracy', 'Accuracy (Test)', 'Precision', 'Recall', 'F1-Score', 'F1-Score (Test)', 'F1-Score (Weighted)', 'F1-Score (Weighted, Test)']
                    
                    plot_labels = []
                    plot_values = []

                  
                    acc_val = metrics.get('accuracy_test', metrics.get('accuracy'))
                    if acc_val is not None:
                        plot_labels.append('Accuracy')
                        plot_values.append(acc_val)
                    
                   
                    prec_val = metrics.get('precision_test', metrics.get('precision'))
                    if prec_val is not None:
                        plot_labels.append('Precision')
                        plot_values.append(prec_val)
                    
                   
                    rec_val = metrics.get('recall_test', metrics.get('recall'))
                    if rec_val is not None:
                        plot_labels.append('Recall')
                        plot_values.append(rec_val)

                    
                    f1_val = metrics.get('f1_score_test', metrics.get('f1_score', metrics.get('f1_weighted_test', metrics.get('f1_weighted'))))
                    if f1_val is not None:
                        plot_labels.append('F1-Score')
                        plot_values.append(f1_val)

                    if plot_values:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        bars = ax.bar(plot_labels, plot_values, color=['#6366f1', '#06b6d4', '#10b981', '#8b5cf6'][:len(plot_values)])
                        ax.set_ylabel('Score')
                        ax.set_title('Metrics Comparison')
                        ax.set_ylim(0, 1)
                        
                        for bar, val in zip(bars, plot_values):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{val:.3f}', ha='center', va='bottom')
                        
                        img_buffer = BytesIO()
                        fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                        img_buffer.seek(0)
                        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                        visualizations['metrics_comparison'] = img_base64
                        plt.close(fig)
                        print("[FLASK]Metrics comparison visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating metrics comparison: {str(e)}")
            
           
            try:
                y_pred_proba = results.get('y_pred_proba') or results.get('y_pred_proba_test')
                if y_pred_proba is not None:
                    if isinstance(y_pred_proba, list):
                        y_pred_proba = np.array(y_pred_proba)
                    
                    from sklearn.metrics import roc_curve, auc
                    
                
                    if y_pred_proba.ndim == 1:
                        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                        roc_auc = auc(fpr, tpr)
                        
                        fig, ax = plt.subplots(figsize=(8, 6))
                        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
                        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                        ax.set_xlim([0.0, 1.0])
                        ax.set_ylim([0.0, 1.05])
                        ax.set_xlabel('False Positive Rate')
                        ax.set_ylabel('True Positive Rate')
                        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
                        ax.legend(loc="lower right")
                        
                        img_buffer = BytesIO()
                        fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                        img_buffer.seek(0)
                        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                        visualizations['roc_curve'] = img_base64
                        plt.close(fig)
                        print("[FLASK]ROC curve visualization generated")
                    
                    elif y_pred_proba.ndim == 2 and problem_type != 'clustering': 
                      
                        y_test_flat = y_test.ravel() if hasattr(y_test, 'ravel') else y_test
                     
                        if not isinstance(y_pred_proba, np.ndarray):
                            y_pred_proba = np.array(y_pred_proba)
                        
                        fpr_micro, tpr_micro, _ = roc_curve(y_test_flat, y_pred_proba.ravel())
                        roc_auc_micro = auc(fpr_micro, tpr_micro)

                       
                        fpr_macro_list = []
                        tpr_macro_list = []
                        for i in range(y_pred_proba.shape[1]): 
                            if y_test_flat.shape == y_pred_proba[:, i].shape:
                                fpr_macro_list.append(roc_curve(y_test_flat == i, y_pred_proba[:, i])[0])
                                tpr_macro_list.append(roc_curve(y_test_flat == i, y_pred_proba[:, i])[1])
                            else:
                                print(f"[FLASK] Warning: Shape mismatch for class {i} ROC calculation. y_test_flat shape: {y_test_flat.shape}, y_pred_proba[:, i] shape: {y_pred_proba[:, i].shape}")


                        if fpr_macro_list and tpr_macro_list:
                            all_fpr = np.unique(np.concatenate(fpr_macro_list)) 
                            mean_tpr = np.mean([np.interp(all_fpr, fpr, tpr) for fpr, tpr in zip(fpr_macro_list, tpr_macro_list)], axis=0)
                            roc_auc_macro = auc(all_fpr, mean_tpr)
                            
                            fig, ax = plt.subplots(figsize=(8, 6))
                            ax.plot(fpr_micro, tpr_micro,
                                    label=f'micro-average ROC curve (area = {roc_auc_micro:.2f})',
                                    color='deeppink', linestyle=':', linewidth=4)

                            ax.plot(all_fpr, mean_tpr,
                                    label=f'macro-average ROC curve (area = {roc_auc_macro:.2f})',
                                    color='navy', linestyle=':', linewidth=4)

                            ax.plot([0, 1], [0, 1], 'k--', lw=2)
                            ax.set_xlim([0.0, 1.0])
                            ax.set_ylim([0.0, 1.05])
                            ax.set_xlabel('False Positive Rate')
                            ax.set_ylabel('True Positive Rate')
                            ax.set_title('Receiver Operating Characteristic (ROC) Curve - Multiclass')
                            ax.legend(loc="lower right")
                            
                            img_buffer = BytesIO()
                            fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                            img_buffer.seek(0)
                            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                            visualizations['roc_curve'] = img_base64
                            plt.close(fig)
                            print("[FLASK]Multiclass ROC curve visualization generated")
                        else:
                            print("[FLASK] Warning: No valid data for macro-average ROC curve.")
            except Exception as e:
                print(f"[FLASK]  Error generating ROC curve: {str(e)}")
        
        elif problem_type == 'regression':
           
            try:
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.scatter(y_test, y_pred, alpha=0.6, color='#6366f1')
                ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
                ax.set_xlabel('Actual Values')
                ax.set_ylabel('Predicted Values')
                ax.set_title('Actual vs Predicted Values')
                ax.grid(True, alpha=0.3)
                ax.legend()
                
                img_buffer = BytesIO()
                fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                img_buffer.seek(0)
                img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                visualizations['actual_vs_predicted'] = img_base64
                plt.close(fig)
                print("[FLASK]Actual vs Predicted visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating actual vs predicted: {str(e)}")
            
         
            try:
                residuals = y_test - y_pred
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.scatter(y_pred, residuals, alpha=0.6, color='#06b6d4')
                ax.axhline(y=0, color='r', linestyle='--', lw=2)
                ax.set_xlabel('Predicted Values')
                ax.set_ylabel('Residuals')
                ax.set_title('Residuals Plot')
                ax.grid(True, alpha=0.3)
                
                img_buffer = BytesIO()
                fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                img_buffer.seek(0)
                img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                visualizations['residuals'] = img_base64
                plt.close(fig)
                print("[FLASK]Residuals visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating residuals: {str(e)}")
            
          
            try:
                metrics = results.get('metrics', {})
                if metrics:
                    metric_names = ['r2_test', 'rmse_test', 'mae_test']
                    metric_labels = ['R² Score', 'RMSE', 'MAE']
                    values = [metrics.get(m, metrics.get(m.replace('_test', ''), 0)) for m in metric_names]
                    
                    if any(v != 0 for v in values):
                        fig, ax = plt.subplots(figsize=(10, 6))
                        bars = ax.bar(metric_labels, values, color=['#6366f1', '#ec4899', '#f59e0b'])
                        ax.set_ylabel('Value')
                        ax.set_title('Regression Metrics')
                        
                        for bar, val in zip(bars, values):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{val:.3f}', ha='center', va='bottom')
                        
                        img_buffer = BytesIO()
                        fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                        img_buffer.seek(0)
                        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                        visualizations['metrics_comparison'] = img_base64
                        plt.close(fig)
                        print("[FLASK]Regression metrics visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating regression metrics: {str(e)}")
        
        elif problem_type == 'clustering':
            print(f"[FLASK]  Processing clustering visualizations")
            print(f"[FLASK] Model type: {type(model)}")
            print(f"[FLASK] Available results keys: {list(results.keys())}")
            print(f"[FLASK] Has centroids in results: {'centroids' in results}")
            
            try:
               
                raw_df = load_dataset_from_disk(session_id)
                
                print(f"[FLASK] Raw data shape: {raw_df.shape if raw_df is not None else 'None'}")
                
                if raw_df is not None:
                    try:
                        from sklearn.model_selection import train_test_split
                        X = raw_df.copy()
                        test_size = results.get('test_size', 0.2)
                     
                        if not isinstance(X, pd.DataFrame):
                           X = pd.DataFrame(X) 

                   
                        y_for_split = results.get('y_true_test') or results.get('target_column')
                        if y_for_split and isinstance(y_for_split, str) and y_for_split in X.columns:
                           
                            stratify_target = None
                            if X[y_for_split].nunique() > 1 and X[y_for_split].nunique() < len(X[y_for_split]):
                                stratify_target = X[y_for_split]

                            _, X_test, _, _ = train_test_split(X, X[y_for_split], test_size=test_size, random_state=42, stratify=stratify_target)
                        else:
                            _, X_test, _, _ = train_test_split(X, test_size=test_size, random_state=42)
                        
                        labels = model.labels_ if hasattr(model, 'labels_') else results.get('y_pred', [])
                        
                        centroids = results.get('centroids')
                        if centroids is None and hasattr(model, 'cluster_centers_'):
                            centroids = model.cluster_centers_.tolist()
                        
                        print(f"[FLASK] Labels: {type(labels)}, shape: {np.array(labels).shape if labels is not None and len(labels) > 0 else 'empty'}")
                        print(f"[FLASK] Centroids: {type(centroids)}, available: {centroids is not None}")
                        print(f"[FLASK] X_test shape: {X_test.shape}")
                        
                        if labels is not None and len(labels) > 0:
                       
                          if centroids is not None and isinstance(centroids, list):
                            centroids = np.array(centroids)
                          
                          print(f"[FLASK] Centroids shape: {centroids.shape if centroids is not None else 'None'}")
                          
                          
                          cluster_scatter_img = ClusteringVisualizer.create_cluster_scatter(
                            X_test, labels, centroids
                          )
                          
                          if cluster_scatter_img:
                            visualizations['cluster_scatter'] = cluster_scatter_img
                            print("[FLASK]Cluster scatter visualization generated")
                          else:
                            print("[FLASK]  Cluster scatter returned None")
                        else:
                          print("[FLASK]  No valid labels found for clustering visualization")
                    except Exception as e:
                        print(f"[FLASK]  Error generating cluster scatter (test data): {str(e)}")
                        import traceback
                        traceback.print_exc()
                    
            
                    if 'cluster_scatter' not in visualizations:
                        try:
                          print("[FLASK]  Falling back to full data for cluster scatter")
                          X = raw_df.copy() if raw_df is not None else None
                          if X is not None:
                            labels = model.labels_ if hasattr(model, 'labels_') else results.get('y_pred', [])
                            
                            centroids = results.get('centroids')
                            if centroids is None and hasattr(model, 'cluster_centers_'):
                              centroids = model.cluster_centers_.tolist()
                            
                            if labels is not None and len(labels) > 0:
                           
                              if centroids is not None and isinstance(centroids, list):
                                centroids = np.array(centroids)
                              
                              print(f"[FLASK] Fallback - Labels: {type(labels)}, X shape: {X.shape}, Centroids shape: {centroids.shape if centroids is not None else 'None'}")
                              
                              cluster_scatter_img = ClusteringVisualizer.create_cluster_scatter(
                                X, labels, centroids
                              )
                              
                              if cluster_scatter_img:
                                visualizations['cluster_scatter'] = cluster_scatter_img
                                print("[FLASK]Cluster scatter visualization generated (full data)")
                              else:
                                print("[FLASK]  Fallback cluster scatter also returned None")
                            else:
                              print("[FLASK]  No valid labels in fallback either")
                        except Exception as e:
                          print(f"[FLASK]  Error generating cluster scatter (full data): {str(e)}")
                          import traceback
                          traceback.print_exc()
                else:
                  print("[FLASK]  Raw dataset not found for clustering visualization")
            except Exception as e:
                print(f"[FLASK] Error in cluster scatter generation: {str(e)}")
                import traceback
                traceback.print_exc()
            
            try:
                centroids = results.get('centroids')
                if centroids is not None:
                    
                    print("[FLASK] Centroids visualization handled by JSON visualization data")
            except Exception as e:
                print(f"[FLASK]  Centroids plot generation skipped: {str(e)}")
            
            try:
                inertia = results.get('inertia')
                cluster_validation = results.get('cluster_validation', [])
                
                if cluster_validation and len(cluster_validation) > 0:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    fig.patch.set_facecolor('#1e293b')
                    ax.set_facecolor('#1e293b')
                    
                    ks = [item.get('k') for item in cluster_validation]
                    
                    silhouettes = [item.get('silhouette', 0) for item in cluster_validation]
                    
                    ax.plot(ks, silhouettes, 'o-', linewidth=2.5, markersize=8, color='#06b6d4')
                    ax.fill_between(ks, silhouettes, alpha=0.2, color='#06b6d4')
                    ax.set_xlabel('Number of Clusters (k)', fontsize=12, color='#cbd5e1')
                    ax.set_ylabel('Silhouette Score', fontsize=12, color='#cbd5e1')
                    ax.set_title('Elbow Method - Cluster Validation', fontsize=14, fontweight='bold', pad=20, color='#f1f5f9')
                    ax.grid(True, alpha=0.3, color='#334155')
                    
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_color('#334155')
                    ax.spines['bottom'].set_color('#334155')
                    
                
                    ax.tick_params(colors='# cbd5e1')
                    
                    plt.tight_layout()
                    
                    img_buffer = BytesIO()
                    fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                    img_buffer.seek(0)
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    visualizations['elbow_method'] = img_base64
                    plt.close(fig)
                    print("[FLASK]Elbow method visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating elbow method: {str(e)}")
            
           
            try:
                cluster_validation = results.get('cluster_validation', [])
                if cluster_validation:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ks = [item.get('k') for item in cluster_validation]
                    silhouettes = [item.get('silhouette', 0) for item in cluster_validation]
                    
                    ax.plot(ks, silhouettes, 'o-', linewidth=2, markersize=8, color='#6366f1')
                    ax.set_xlabel('Number of Clusters (k)')
                    ax.set_ylabel('Silhouette Score')
                    ax.set_title('Cluster Validation Curve')
                    ax.grid(True, alpha=0.3)
                    
                    img_buffer = BytesIO()
                    fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                    img_buffer.seek(0)
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    visualizations['cluster_validation'] = img_base64
                    plt.close(fig)
                    print("[FLASK]Cluster validation visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating cluster validation: {str(e)}")
           
            try:
                metrics = results.get('metrics', {})
                if metrics:
                    silhouette = metrics.get('silhouette_score', 0)
                    n_clusters = metrics.get('n_clusters', 0)
                    
                    fig, ax = plt.subplots(figsize=(8, 6))
                    values = [silhouette]
                    labels = [f'Silhouette\n({n_clusters} clusters)']
                    
                    bars = ax.bar(labels, values, color=['#6366f1'])
                    ax.set_ylabel('Score')
                    ax.set_title('Clustering Metrics')
                    ax.set_ylim(0, 1)
                    
                    for bar, val in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{val:.3f}', ha='center', va='bottom')
                    
                    img_buffer = BytesIO()
                    fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                    img_buffer.seek(0)
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    visualizations['metrics_comparison'] = img_base64
                    plt.close(fig)
                    print("[FLASK]Clustering metrics visualization generated")
            except Exception as e:
                print(f"[FLASK]  Error generating clustering metrics: {str(e)}")
    
    except Exception as e:
        print(f"[FLASK] Error in visualization generation: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print(f"[FLASK] Generated {len(visualizations)} visualizations total: {list(visualizations.keys())}")
    return visualizations

def generate_explanations(results):
    """Generate task-specific explanations based on metrics"""
    problem_type = results.get('problem_type', '')
    metrics = results.get('metrics', {})
    
    explanation = {}
    
    try:
        if problem_type in ['classification', 'binary_classification']:
            accuracy = metrics.get('accuracy_test', metrics.get('accuracy', 0))
            f1 = metrics.get('f1_score_test', metrics.get('f1_score', 0))
            
            if accuracy >= 0.95:
                interpretation = "Excellent - Très haute précision"
            elif accuracy >= 0.85:
                interpretation = "Bonne - Solide performance de classification"
            elif accuracy >= 0.70:
                interpretation = "Moyenne - Performance acceptable"
            else:
                interpretation = "Faible - Envisager des améliorations du modèle"
            
            explanation = {
                'title': 'Résultats de Classification',
                'primary_metric': f'Précision : {accuracy:.2%}',
                'interpretation': interpretation,
                'secondary_metric': f'F1-Score : {f1:.2%}',
                'secondary_interpretation': 'Métrique pondérée tenant compte de la distribution des classes',
                'warnings': []
            }
            
         
            if f1 < accuracy - 0.1:
                explanation['warnings'].append('F1-Score significativement plus bas que la Précision - Le modèle peut être biaisé')
        
        elif problem_type == 'regression':
            r2 = metrics.get('r2_test', metrics.get('r2_score', 0))
            rmse = metrics.get('rmse_test', metrics.get('rmse', 0))
            
            if r2 >= 0.9:
                interpretation = 'Excellent - Le modèle explique plus de 90 % de la variance'
            elif r2 >= 0.7:
                interpretation = 'Bonne - Le modèle explique 70-90 % de la variance'
            elif r2 >= 0.5:
                interpretation = 'Moyenne - Le modèle explique 50-70 % de la variance'
            else:
                interpretation = 'Faible - Le modèle explique moins de 50 % de la variance'
            
            explanation = {
                'title': 'Résultats de Régression',
                'primary_metric': f'Score R² : {r2:.4f}',
                'interpretation': interpretation,
                'secondary_metric': f'RMSE : {rmse:.4f}',
                'secondary_interpretation': 'Un RMSE plus bas indique un meilleur ajustement',
                'warnings': []
            }
            
            if r2 < 0.5:
                explanation['warnings'].append('R² faible - Envisager l\'ingénierie des caractéristiques ou la sélection du modèle')
        
        elif problem_type == 'clustering':
            silhouette = metrics.get('silhouette_score', 0)
            n_clusters = metrics.get('n_clusters', 0)
            
            if silhouette >= 0.7:
                interpretation = 'Excellent - Forte séparation des clusters'
            elif silhouette >= 0.5:
                interpretation = 'Bonne - Séparation raisonnable des clusters'
            elif silhouette >= 0.25:
                interpretation = 'Moyenne - Faible séparation des clusters'
            else:
                interpretation = 'Faible - Les clusters se chevauchent fortement'
            
            explanation = {
                'title': 'Résultats de Clustering',
                'primary_metric': f'Score Silhouette : {silhouette:.4f}',
                'interpretation': interpretation,
                'cluster_info': f'Nombre de clusters : {n_clusters}',
                'warnings': []
            }
            
            if silhouette < 0.3:
                explanation['warnings'].append('Score silhouette bas - Essayer d\'ajuster le nombre de clusters')
    
    except Exception as e:
        print(f"[FLASK] Error generating explanations: {str(e)}")
    
    return explanation


@app.route("/api/visualization-data", methods=["GET"])
def get_visualization_data():
    """
    New endpoint that returns JSON data for interactive visualizations
    instead of base64 encoded PNG images
    """
    try:
        session_id = session.get('session_id')
        
        if not session_id:
            return jsonify({"success": False, "error": "Session not initialized"}), 401
        
        results = load_model_results(session_id)
        
        if not results:
            return jsonify({"success": False, "error": "No results available"}), 404
        
        problem_type = results.get('problem_type')
        
 
        from utils.json_visualization_data import VisualizationDataGenerator
        
        viz_data = {}
        
        if problem_type == 'regression':
            viz_data = VisualizationDataGenerator.generate_regression_data(results)
        elif problem_type == 'classification':
            viz_data = VisualizationDataGenerator.generate_classification_data(results)
        elif problem_type == 'clustering':
            X_test_data = results.get('X_test', None)
            print(f"[FLASK] X_test available from results: {X_test_data is not None}")
            if X_test_data is not None:
                print(f"[FLASK] X_test shape: {np.array(X_test_data).shape if isinstance(X_test_data, list) else X_test_data.shape}")
            
            viz_data = VisualizationDataGenerator.generate_clustering_data(results, X_test_data)
        
        return jsonify({
            "success": True,
            "problem_type": problem_type,
            "model_name": results.get('model_name'),
            "data": viz_data
        }), 200
    
    except Exception as e:
        print(f"[FLASK] Error generating visualization data: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    print("\n" + "="*60)
    print(" ML API Server démarrage...")
    print("="*60)
    print(f" Serveur: http://localhost:5000")
    print(f" CORS activé pour: http://localhost:3000")
  
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
