
import pandas as pd
import sys
import os
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


from preprocessing.data_preprocessing import load_data, preprocess_data


def train_kmeans(X, n_clusters=3, random_state=42):    
    print(f"\nK-Means - {n_clusters} clusters")
    
    start_time = time.time()

    model = SklearnKMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = model.fit_predict(X)
   
    silhouette = silhouette_score(X, clusters)
    davies_bouldin = davies_bouldin_score(X, clusters)
    calinski_harabasz = calinski_harabasz_score(X, clusters)
    inertia = model.inertia_
    
    training_time = time.time() - start_time
    
    print(f"Silhouette Score    : {silhouette:.4f} (plus proche de 1 = meilleur)")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f} (plus proche de 0 = meilleur)")
    print(f"Calinski-Harabasz   : {calinski_harabasz:.2f} (plus élevé = meilleur)")
    print(f"Inertia             : {inertia:.2f}")
    print(f"Temps d'entraînement: {training_time:.2f}s")
    
    #Distribution des clusters
    unique, counts = np.unique(clusters, return_counts=True)
    print(f"\nDistribution des clusters :")
    for cluster_id, count in zip(unique, counts):
        print(f"  Cluster {cluster_id}: {count} échantillons ({count/len(clusters)*100:.1f}%)")
    
    return {
        'model': model,
        'clusters': clusters,
        'silhouette_score': silhouette,
        'davies_bouldin_score': davies_bouldin,
        'calinski_harabasz_score': calinski_harabasz,
        'inertia': inertia,
        'training_time': training_time,
        'cluster_centers': model.cluster_centers_,
        'n_clusters': n_clusters
    }


def run_kmeans_model(file_path, n_clusters=3, target_column=None, ordinal_mapping=None, scale=True, handle_outliers_flag=True, outlier_method="IQR"):
    print("\nDémarrage du pipeline K#Means Clustering.")
    
    print(f"\nChargement du fichier : {file_path}")
    df = preprocess_data(
        file_path,
        ordinal_mapping=ordinal_mapping,
        scale=scale,
        handle_outliers_flag=handle_outliers_flag,
        outlier_method=outlier_method
    )
    
    print(f"Données prétraitées : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    if target_column and target_column in df.columns:
        print(f"\nExclusion de la colonne : {target_column}")
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X = df
        y = None
    
    print(f"Nombre de features pour clustering : {X.shape[1]}")
    print(f"Nombre d'échantillons : {X.shape[0]}")
    
  
    if n_clusters > X.shape[0]:
        raise ValueError(f"Le nombre de clusters ({n_clusters}) ne peut pas dépasser le nombre d'échantillons ({X.shape[0]})")
    
    if n_clusters < 2:
        raise ValueError(f"Le nombre de clusters doit être au moins 2 (reçu: {n_clusters})")
    
    print(f"\nEntraînement K-Means avec {n_clusters} clusters...")
    
    result = train_kmeans(X, n_clusters=n_clusters)
    

    print("\n" + "="*70)
    print("RÉSULTATS FINAUX")
    print("="*70)
    print(f"Silhouette Score     : {result['silhouette_score']:.4f}")
    print(f"Davies-Bouldin Index : {result['davies_bouldin_score']:.4f}")
    print(f"Calinski-Harabasz    : {result['calinski_harabasz_score']:.2f}")
    print(f"Inertia              : {result['inertia']:.2f}")
    print(f"Temps total          : {result['training_time']:.2f}s")
    
    print("\nPipeline K-Means terminé avec succès")
    
    return {
        'result': result,
        'X': X,
        'y': y,
        'feature_names': X.columns.tolist()
    }



if __name__ == "__main__":
    print("Pour utiliser ce module, appelez la fonction run_kmeans_model()")


import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples


def plot_kmeans_clusters_pca(X, clusters, centers=None):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(6,5))
    plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=clusters,
        alpha=0.7
    )

    if centers is not None:
        centers_pca = pca.transform(centers)
        plt.scatter(
            centers_pca[:, 0],
            centers_pca[:, 1],
            marker='X',
            s=200
        )

    plt.title("Clusters K-Means (visualisation PCA)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.show()



def plot_elbow_method(X, k_range=range(2,11)):
    inertias = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X)
        inertias.append(model.inertia_)

    plt.figure(figsize=(6,4))
    plt.plot(list(k_range), inertias, marker='o')
    plt.xlabel("Nombre de clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method - K-Means")
    plt.show()



def plot_silhouette(X, clusters):
    silhouette_vals = silhouette_samples(X, clusters)
    y_lower = 0

    plt.figure(figsize=(6,5))

    for cluster in np.unique(clusters):
        cluster_vals = silhouette_vals[clusters == cluster]
        cluster_vals.sort()
        y_upper = y_lower + len(cluster_vals)

        plt.barh(range(y_lower, y_upper), cluster_vals)
        y_lower = y_upper

    plt.axvline(np.mean(silhouette_vals), linestyle='--')
    plt.xlabel("Coefficient de silhouette")
    plt.ylabel("Clusters")
    plt.title("Silhouette Plot - K-Means")
    plt.show()



def plot_cluster_distribution(clusters):
    unique, counts = np.unique(clusters, return_counts=True)

    plt.figure(figsize=(5,4))
    plt.bar(unique, counts)
    plt.xlabel("Cluster")
    plt.ylabel("Nombre d'échantillons")
    plt.title("Distribution des clusters")
    plt.show()


def plot_pca_explained_variance(X):
    pca = PCA()
    pca.fit(X)

    plt.figure(figsize=(6,4))
    plt.plot(
        np.cumsum(pca.explained_variance_ratio_),
        marker='o'
    )
    plt.xlabel("Nombre de composantes")
    plt.ylabel("Variance expliquée cumulée")
    plt.title("Variance expliquée par PCA")
    plt.show()



def plot_cluster_centers_heatmap(centers, feature_names):
    plt.figure(figsize=(8,4))
    plt.imshow(centers, aspect='auto')
    plt.yticks(range(len(centers)), [f"Cluster {i}" for i in range(len(centers))])
    plt.xticks(range(len(feature_names)), feature_names, rotation=90)
    plt.colorbar(label="Valeur du centre")
    plt.title("Heatmap des centres de clusters")
    plt.tight_layout()
    plt.show()



def plot_all_kmeans_visualizations(X, result, feature_names):
    plot_elbow_method(X)
    plot_kmeans_clusters_pca(X, result['clusters'], result['cluster_centers'])
    plot_silhouette(X, result['clusters'])
    plot_cluster_distribution(result['clusters'])
    plot_pca_explained_variance(X)
    plot_cluster_centers_heatmap(result['cluster_centers'], feature_names)
