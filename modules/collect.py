# modules/collect.py

import pandas as pd       # Pour manipuler les données sous forme de DataFrame
import random             # Pour générer des valeurs aléatoires
import os                 # Pour gérer les chemins et créer des dossiers


def generer_dataset(nb=500, path="data/etudiants.csv"):
    """
    Génère un dataset artificiel contenant nb étudiants
    et l’enregistre dans un fichier CSV.
    """
    
    # Listes de valeurs possibles pour les variables catégorielles
    sexes = ["Homme", "Femme"]
    type_bac = ["Sciences experimentales", "Techniques", "Eco", "Lettres", "Informatique"]
    logement = ["Famille", "Foyer", "Location"]
    transport = ["Bus", "Voiture", "Marche"]
    
    rows = []   # Liste qui contiendra chaque étudiant sous forme de dictionnaire
    
    # Boucle principale : on génère nb étudiants
    for _ in range(nb):
        
        # Génération aléatoire des caractéristiques de l’étudiant
        age = random.randint(18, 25)
        sexe = random.choice(sexes)
        bac = random.choice(type_bac)
        moy_bac = round(random.uniform(9, 18), 2)
        log = random.choice(logement)
        dist = random.randint(0, 50)
        trans = random.choice(transport)
        assid = random.randint(40, 100)
        moodle = random.randint(0, 120)
        moy1 = round(random.uniform(6, 18), 2)
        moy2 = round(random.uniform(6, 18), 2)
        
        # 10% de chances que l’étudiant soit redoublant
        redouble = random.choice([0, 1]) if random.random() < 0.1 else 0
        
        # La variable cible : réussite = 1 si moyenne annuelle >= 10
        reussite = 1 if (moy1 + moy2) / 2 >= 10 else 0
        
        # Construction d'une ligne représentant un étudiant
        rows.append({
            "age": age, "sexe": sexe, "type_bac": bac, "moyenne_bac": moy_bac,
            "logement": log, "distance_km": dist, "transport": trans,
            "assiduite": assid, "moodle_connexions": moodle,
            "moyenne_sem1": moy1, "moyenne_sem2": moy2,
            "redouble": redouble, "reussite": reussite
        })
    
    # Conversion de la liste en DataFrame pandas
    df = pd.DataFrame(rows)
    
    # Création du dossier si nécessaire (ex: data/)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # Sauvegarde du dataset dans un fichier CSV
    df.to_csv(path, index=False)
    
    # Message de confirmation
    print(f"Dataset généré : {path} ({nb} lignes)")
    
    return df   # Retour du DataFrame généré


# Exécution automatique si le fichier est lancé directement
if __name__ == "__main__":
    generer_dataset()
