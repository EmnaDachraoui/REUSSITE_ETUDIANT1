# app/dashboard.py

# Import des bibliothèques nécessaires
import streamlit as st          # framework pour créer des dashboards interactifs
import pandas as pd             # pour manipuler les données
import joblib                   # pour charger les modèles ML sauvegardés
import numpy as np              # pour manipuler des tableaux numériques
import os                       # pour gérer les chemins
from pathlib import Path        # pour manipuler les chemins de fichiers de manière portable

# 🔹 Fonction pour charger les modèles et les encodeurs
@st.cache_resource
def load_models():
    """
    Charge les modèles entraînés et les encodeurs de labels.
    Utilise Streamlit cache pour éviter de recharger à chaque interaction.
    """
    try:
        # SOLUTION 1 : Chemins avec pathlib (plus lisible et portable)
        base_path = Path(__file__).parent.parent  # remonte d'un niveau par rapport à ce fichier
        model_path = base_path / "models" / "logistic.pkl"
        encoder_path = base_path / "models" / "label_encoders.pkl"
        
        # Vérification que le fichier modèle existe
        if not model_path.exists():
            st.error(f"Fichier non trouvé: {model_path}")
            models_dir = base_path / "models"
            if models_dir.exists():
                st.info(f"Fichiers disponibles: {list(models_dir.glob('*.pkl'))}")
            return None, None
        
        # Chargement du modèle et de l'encodeur
        model = joblib.load(model_path)
        le = joblib.load(encoder_path)
        
        st.sidebar.success("✅ Modèles chargés avec succès")
        return model, le
        
    except Exception as e:
        st.error(f"Erreur lors du chargement des modèles: {str(e)}")
        # Création d'un modèle et encodeurs factices en cas d'erreur
        st.warning("Utilisation d'un modèle de démonstration...")
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder
        
        # Modèle factice simple
        model = LogisticRegression()
        X_demo = np.array([[20, 12.0, 80]])
        y_demo = np.array([1])
        model.fit(X_demo, y_demo)
        
        # Encodeurs factices pour les colonnes catégorielles
        le = {}
        for col in ['sexe', 'type_bac', 'logement', 'transport']:
            encoder = LabelEncoder()
            if col == 'sexe':
                encoder.classes_ = np.array(['Homme', 'Femme'])
            elif col == 'type_bac':
                encoder.classes_ = np.array(['Sciences experimentales', 'Techniques', 'Eco', 'Lettres', 'Informatique'])
            elif col == 'logement':
                encoder.classes_ = np.array(['Famille', 'Foyer', 'Location'])
            elif col == 'transport':
                encoder.classes_ = np.array(['Bus', 'Voiture', 'Marche'])
            le[col] = encoder
        
        return model, le

# 🔹 Configuration de la page Streamlit
st.set_page_config(page_title="Prédiction Réussite Étudiante", layout="centered")
st.title("Prédiction de la réussite étudiante")

# Chargement du modèle et des encodeurs
model, le = load_models()

# Vérification que le modèle est chargé
if model is None:
    st.error("Impossible de charger les modèles. Vérifiez les chemins.")
    st.stop()  # stoppe l'exécution si pas de modèle

# 🔹 Interface utilisateur dans la sidebar
st.sidebar.header("Saisie étudiant")
age = st.sidebar.number_input("Âge", 16, 40, value=20)
sexe = st.sidebar.selectbox("Sexe", ("Homme","Femme"))
type_bac = st.sidebar.selectbox("Type de bac", ("Sciences experimentales","Techniques","Eco","Lettres", "Informatique"))
moyenne_bac = st.sidebar.number_input("Moyenne bac", 0.0, 20.0, value=12.0)
logement = st.sidebar.selectbox("Logement", ("Famille","Foyer","Location"))
distance_km = st.sidebar.number_input("Distance (km)", 0, 200, value=5)
transport = st.sidebar.selectbox("Transport", ("Bus","Voiture","Marche"))
assiduite = st.sidebar.slider("Assiduité (%)", 0, 100, 80)
moodle_conn = st.sidebar.number_input("Connexions Moodle (mois)", 0, 500, 50)
moy1 = st.sidebar.number_input("Moyenne Semestre 1", 0.0, 20.0, 12.0)
moy2 = st.sidebar.number_input("Moyenne Semestre 2", 0.0, 20.0, 12.0)
redouble = st.sidebar.selectbox("Redoublement antérieur", (0,1))

# 🔹 Bouton de prédiction
if st.button("Prédire la réussite"):
    try:
        # Vérifie si les encodeurs existent et sont un dictionnaire
        if isinstance(le, dict):
            # Fonction pour encoder une valeur
            def enc(col, val):
                return int(le[col].transform([val])[0])
        else:
            st.error("Format d'encodeur non reconnu")
            def enc(col, val):
                return 0  # valeur par défaut si erreur
        
        # Préparation des données pour la prédiction
        x = {
            "age":[age], 
            "sexe":[enc('sexe', sexe)], 
            "type_bac":[enc('type_bac', type_bac)],
            "moyenne_bac":[moyenne_bac], 
            "logement":[enc('logement', logement)],
            "distance_km":[distance_km], 
            "transport":[enc('transport', transport)],
            "assiduite":[assiduite], 
            "moodle_connexions":[moodle_conn],
            "moyenne_sem1":[moy1], 
            "moyenne_sem2":[moy2], 
            "redouble":[redouble]
        }
        
        Xpred = pd.DataFrame(x)  # création d'un DataFrame pour le modèle
        pred = model.predict(Xpred)[0]  # prédiction

        # Calcul de la probabilité si le modèle supporte predict_proba
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(Xpred)[0][1]
        else:
            proba = None
        
        # 🔹 Affichage des résultats
        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.success("✅ Réussite prédite")
            else:
                st.error("❌ Échec prédit")
        
        with col2:
            if proba is not None:
                st.metric("Probabilité de réussite", f"{proba*100:.1f}%")
                st.progress(int(proba * 100))  # barre de progression
        
        # 🔹 Recommandations basées sur la prédiction
        st.subheader("📋 Recommandations")
        if pred == 0:
            st.warning(""" 
            **Actions recommandées :**
            1. Accompagnement pédagogique renforcé
            2. Tutorat personnalisé
            3. Suivi régulier des absences
            4. Soutien psychologique si nécessaire
            """)
        else:
            st.info("""
            **Continuez ainsi !**
            1. Maintenir l'assiduité
            2. Participer aux activités facultatives
            3. Utiliser les ressources Moodle
            """)
            
    except Exception as e:
        st.error(f"Erreur lors de la prédiction: {str(e)}")
        st.info("Vérifiez que les encodeurs correspondent aux données d'entrée")
