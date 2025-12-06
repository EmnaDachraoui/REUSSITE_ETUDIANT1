# modules/utils.py

# Import des bibliothèques nécessaires
import pandas as pd                           # pour manipuler les données sous forme de DataFrame
from sklearn.preprocessing import LabelEncoder  # pour encoder des variables catégorielles en valeurs numériques
from sklearn.model_selection import train_test_split  # pour séparer les données en train/test

# Fonction pour préparer les données pour l'entraînement des modèles
def prepare_data(path="data/etudiants.csv", target="reussite", test_size=0.2, random_state=42):
    """
    Prépare les données pour l'entraînement ML :
    - charge le CSV
    - supprime les valeurs manquantes
    - encode les colonnes catégorielles
    - sépare les données en train/test
    - retourne X_train, X_test, y_train, y_test et les LabelEncoders
    """
    
    # 1️⃣ Chargement du fichier CSV dans un DataFrame
    df = pd.read_csv(path)
    
    # 2️⃣ Suppression des lignes contenant des valeurs manquantes
    df = df.dropna()  # simple nettoyage; adapter selon besoin (ex: imputation)
    
    # 3️⃣ Encodage des variables catégorielles en numériques
    le = {}  # dictionnaire pour stocker les encodeurs pour chaque colonne
    for col in ["sexe","type_bac","logement","transport"]:
        df[col] = df[col].astype(str)          # s'assure que les colonnes sont des chaînes de caractères
        le[col] = LabelEncoder()               # crée un encodeur pour la colonne
        df[col] = le[col].fit_transform(df[col])  # encode les valeurs et remplace la colonne
    
    # 4️⃣ Séparation des features (X) et de la cible (y)
    X = df.drop(columns=[target])  # toutes les colonnes sauf la cible
    y = df[target]                 # colonne cible
    
    # 5️⃣ Séparation en ensembles d'entraînement et de test
    # stratify=y permet de conserver la même répartition de la cible dans train et test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 6️⃣ Retourne les données séparées et les encodeurs
    return X_train, X_test, y_train, y_test, le
