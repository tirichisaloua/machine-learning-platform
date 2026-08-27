import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from scipy.stats.mstats import winsorize
import os


def load_data(file_path):
    """
    Charge un fichier CSV ou Excel en DataFrame.
    """
    if not os.path.exists(file_path):
        raise ValueError(f"Le fichier n'existe pas : {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext in [".xls", ".xlsx"]:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Format de fichier non supporté : {ext}")

    if df.empty:
        raise ValueError("Le fichier est vide !")

    return df


def analyze_data(df):
    analysis = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicated_rows": df.duplicated().sum()
    }
    return analysis



def clean_strings(df):
    df = df.copy()
    for col in df.select_dtypes(include=["object", "category"]).columns:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)
    return df


def remove_duplicates(df):
    return df.drop_duplicates()



def detect_column_types(df):
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numerical_cols, categorical_cols



def handle_missing_values(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype in ["int64", "float64"]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df



def encode_categorical(df):
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df_encoded


def encode_ordinal(df, ordinal_mapping):
    df = df.copy()
    for col, order in ordinal_mapping.items():
        if col in df.columns:
            df[col] = pd.Categorical(df[col], categories=order, ordered=True).codes
    return df



def scale_numeric(df, method="standard"):
    df = df.copy()
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        return df
    df[num_cols] = scaler.fit_transform(df[num_cols])
    return df



def drop_useless_columns(df, missing_threshold=0.5):
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().mean() > missing_threshold or df[col].nunique() <= 1:
            df.drop(columns=[col], inplace=True)
    return df



def handle_outliers(df, method="IQR"):
    df = df.copy()
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in num_cols:
        if method == "IQR":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df[col] = np.where(df[col] < lower, lower, df[col])
            df[col] = np.where(df[col] > upper, upper, df[col])

        elif method == "Z-score":
            mean = df[col].mean()
            std = df[col].std()
            z = (df[col] - mean) / std
            df[col] = np.where(z < -3, mean, df[col])
            df[col] = np.where(z > 3, mean, df[col])

        elif method == "winsorize":
            df[col] = winsorize(df[col], limits=[0.01, 0.01])

    return df



def split_data(df, target_col, test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)



def preprocess_data(
    csv_path,
    ordinal_mapping=None,
    scale=True,
    handle_outliers_flag=True,
    outlier_method="IQR"
):
    df = load_data(csv_path)
    df = clean_strings(df)
    df = remove_duplicates(df)
    df = drop_useless_columns(df)
    df = handle_missing_values(df)

    if ordinal_mapping:
        df = encode_ordinal(df, ordinal_mapping)

    df = encode_categorical(df)

    if handle_outliers_flag:
        df = handle_outliers(df, method=outlier_method)

    if scale:
        df = scale_numeric(df)

    return df


def histogramme(df):
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df[num_cols].hist(figsize=(15, 10), bins=30)
    plt.suptitle("Histogramme des valeurs numériques")
    plt.show()


def boxplot(df):
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    plt.figure(figsize=(15, 10))
    df[num_cols].boxplot()
    plt.xticks(rotation=45)
    plt.title("Boxplot")
    plt.show()


def plot_chart(df):
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        plt.figure(figsize=(15, 10))
        df[col].value_counts().plot(kind="bar")
        plt.title(f"Diagramme en barres : {col}")
        plt.xlabel(col)
        plt.ylabel("Fréquence")
        plt.show()


def corr_matrix(df):
    num_df = df.select_dtypes(include=["int64", "float64"])
    plt.figure(figsize=(12, 8))
    sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Matrice de corrélation")
    plt.show()


def plot_scatter(df, x_col, y_col):
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x=x_col, y=y_col)
    plt.title(f"Nuage de points : {x_col} vs {y_col}")
    plt.show()


def vals_manquantes(df):
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
    plt.title("Visualisation des valeurs manquantes")
    plt.show()



import glob

if __name__ == "__main__":
    data_files = glob.glob("data/*.csv")  

    for file_path in data_files:
        print(f"\n--- Traitement du fichier : {file_path} ---\n")
        
   
        df = load_data(file_path)
        print("Données chargées :", df.shape)

        analysis = analyze_data(df)
        print("Analyse :", analysis)

        
        histogramme(df)
        boxplot(df)
        plot_chart(df)
        corr_matrix(df)
        vals_manquantes(df)

  
        df_processed = preprocess_data(file_path)
        print("Données après preprocessing :", df_processed.shape)

         
        histogramme(df_processed)
        boxplot(df_processed)
        corr_matrix(df_processed)
