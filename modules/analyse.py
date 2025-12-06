# modules/analyse.py

# Import des bibliothèques nécessaires
import pandas as pd                # pour manipuler les données sous forme de DataFrame
import seaborn as sns              # pour créer des visualisations statistiques
import matplotlib.pyplot as plt    # pour créer et sauvegarder des graphiques
import os                          # pour interagir avec le système de fichiers (création de dossiers, chemins, etc.)

# Fonction pour charger les données depuis un fichier CSV
def load_data(path="data/etudiants.csv"):
    # Retourne un DataFrame pandas contenant les données du fichier CSV
    return pd.read_csv(path)

# Fonction pour afficher les statistiques générales du DataFrame
def stats_generales(df):
    print("Shape:", df.shape)               # affiche le nombre de lignes et de colonnes
    print(df.describe(include='all'))       # affiche les statistiques descriptives pour toutes les colonnes
    print("\nValeurs manquantes par colonne:\n", df.isnull().sum())  # affiche le nombre de valeurs manquantes pour chaque colonne

# Fonction pour afficher des indicateurs spécifiques
def indicateurs(df):
    print("\nTaux de réussite global:")
    print(df['reussite'].value_counts(normalize=True))  # proportion de chaque classe dans la colonne 'reussite'
    
    print("\nMoyenne par type de bac:")
    # calcule la moyenne des moyennes sem1 et sem2 regroupée par type de bac
    print(df.groupby('type_bac')[['moyenne_sem1','moyenne_sem2']].mean())

# Fonction pour générer et sauvegarder plusieurs graphiques
def plot_all(df, outdir="output_plots"):
    os.makedirs(outdir, exist_ok=True)   # crée le dossier de sortie s'il n'existe pas déjà
    
    # 1. Comptage des étudiants par type de bac
    sns.countplot(x='type_bac', data=df)
    plt.title("Répartition par type de bac")
    plt.savefig(f"{outdir}/type_bac_count.png")  # sauvegarde le graphique
    plt.clf()  # vide la figure pour préparer le prochain graphique
    
    # 2. Boxplot des moyennes sem1 selon la réussite
    sns.boxplot(x='reussite', y='moyenne_sem1', data=df)
    plt.title("Moyenne sem1 vs réussite")
    plt.savefig(f"{outdir}/box_moy1_reussite.png")
    plt.clf()
    
    # 3. Scatter plot assiduité vs moyenne sem1, coloré par réussite
    sns.scatterplot(x='assiduite', y='moyenne_sem1', hue='reussite', data=df)
    plt.title("Assiduité vs Moyenne Sem1")
    plt.savefig(f"{outdir}/assiduite_moy1.png")
    plt.clf()
    
    # 4. Heatmap des corrélations entre colonnes numériques
    sns.heatmap(df.select_dtypes(include='number').corr(), annot=True)
    plt.title("Heatmap corrélations")
    plt.savefig(f"{outdir}/heatmap_corr.png")
    plt.clf()
    
    print("Plots sauvegardés dans", outdir)  # message pour confirmer la sauvegarde

# Bloc principal : exécuté uniquement si le script est lancé directement
if __name__ == "__main__":
    df = load_data()        # chargement des données
    stats_generales(df)     # affichage des statistiques générales
    indicateurs(df)         # affichage des indicateurs spécifiques
    plot_all(df)            # génération et sauvegarde des graphiques
