# 🧠 ML Platform — Plateforme Interactive de Machine Learning

Application web complète permettant d'analyser des données, d'entraîner des modèles de Machine Learning et de visualiser leur fonctionnement étape par étape — sans écrire une seule ligne de code.

**Analyze Your Data. Train Intelligent Models. Visualize Powerful Insights.**

---

## 🎯 Objectif du projet

Ce projet a pour but de rendre le Machine Learning accessible et compréhensible en offrant une interface visuelle complète pour :

- Importer et prétraiter un dataset (CSV, Excel)
- Choisir parmi **16 algorithmes** de régression, classification et clustering
- Entraîner un modèle et suivre son fonctionnement **étape par étape** (ex : construction d'un arbre de décision, itérations de K-Means)
- Visualiser les résultats (courbes, matrices de confusion, frontières de décision)
- Évaluer les performances et exporter le modèle entraîné

---

## 🏗️ Architecture

Le projet est composé de deux parties :

```
ml-platform/
├── app/                    # Frontend Next.js (App Router) — pages de l'application
│   ├── app/                # Pages du workflow ML (import, preprocessing, training, evaluation...)
│   ├── about/               # Page à propos
│   └── documentation/       # Documentation utilisateur
├── components/              # Composants React réutilisables (visualisations, UI)
│   ├── ui/                   # Composants d'interface (shadcn/ui)
│   └── visualizations/       # Composants de graphiques (classification, clustering, régression)
├── lib/                     # Client API et utilitaires frontend
├── ui/                      # Backend Flask (Python)
│   ├── app.py                 # Point d'entrée de l'API Flask
│   ├── Models_Machine_Learning/  # Implémentations des algorithmes ML
│   ├── preprocessing/         # Pipeline de nettoyage et transformation des données
│   ├── utils/                  # Visualisation, export, recommandation de modèles
│   └── templates/              # Templates HTML (interface Flask autonome)
└── requirements.txt / package.json
```

**Stack technique :**
- **Frontend** : Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts, shadcn/ui
- **Backend** : Flask, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
- **Autres** : Flask-CORS (communication frontend/backend), Joblib (export de modèles)

---

## 🤖 Algorithmes disponibles

### Régression
- Régression Linéaire (simple & multiple)
- Régression Polynomiale
- K-Nearest Neighbors (KNN)
- Support Vector Regression (SVR)
- Arbre de Décision
- Random Forest
- Réseau de Neurones (MLP)

### Classification
- Régression Logistique
- Arbre de Décision
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Réseau de Neurones (Deep Learning)

### Clustering
- K-Means

Chaque algorithme dispose d'un module de suivi **step-by-step** (`*_steps.py`) qui capture les étapes intermédiaires de l'entraînement pour permettre une visualisation pédagogique du fonctionnement interne du modèle.

---

## ✨ Fonctionnalités principales

- **Import de données** : CSV, Excel (.xlsx, .xls), avec datasets d'exemple intégrés (Iris, Breast Cancer, California Housing)
- **Preprocessing interactif** : gestion des valeurs manquantes, encodage, normalisation, split train/test
- **Sélection de modèle assistée** : recommandation automatique selon le type de données et de tâche
- **Visualisation d'algorithmes** : animation du fonctionnement interne (construction d'arbres, convergence K-Means, frontières de décision)
- **Évaluation complète** : métriques adaptées à chaque type de tâche (accuracy, F1, R², matrice de confusion, courbes ROC)
- **Export** : modèles entraînés (.pkl), rapports et visualisations

---

## 🚀 Installation et lancement

### Prérequis
- Node.js 18+
- Python 3.10+

### 1. Backend (Flask)

```bash
cd ui
pip install -r requirements.txt
python app.py
```
Le serveur backend démarre sur `http://localhost:5000`

### 2. Frontend (Next.js)

```bash
# À la racine du projet
npm install
# ou : pnpm install
npm run dev
```
L'application est accessible sur `http://localhost:3000`

---

## 📸 Aperçu

*(Ajoute ici 2-3 captures d'écran de l'application : page d'import, visualisation d'algorithme, page de résultats)*

---

## 👩‍💻 Auteur

**Saloua Tirichi**
Étudiante en Master Intelligence Artificielle & Science des Données
📧 tirichisaloua7@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/saloua-tirichi-a80490)
