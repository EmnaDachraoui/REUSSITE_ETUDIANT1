# modules/models.py

# Import des bibliothèques nécessaires
import joblib  # pour sauvegarder et charger des modèles ML
from sklearn.linear_model import LogisticRegression             # modèle de régression logistique
from sklearn.ensemble import RandomForestClassifier             # modèle d'ensemble Random Forest
from sklearn.svm import SVC                                     # Support Vector Classifier
from sklearn.neighbors import KNeighborsClassifier              # K-Nearest Neighbors
from sklearn.metrics import (accuracy_score, precision_score, 
                             recall_score, f1_score, 
                             confusion_matrix, classification_report)  # métriques d'évaluation

# Import d'une fonction utilitaire pour préparer les données
from modules.utils import prepare_data

# Fonction pour évaluer un modèle sur différentes métriques
def evaluer(y_true, y_pred):
    """
    Calcule plusieurs métriques d'évaluation pour un modèle :
    - accuracy : taux de bonnes prédictions
    - precision : proportion de prédictions positives correctes
    - recall : capacité à détecter les vrais positifs
    - f1 : moyenne harmonique entre precision et recall
    - confusion : matrice de confusion (TP, FP, FN, TN)
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),                     # exactitude globale
        "precision": precision_score(y_true, y_pred, zero_division=0),  # précision pour la classe positive
        "recall": recall_score(y_true, y_pred, zero_division=0),        # rappel (sensibilité)
        "f1": f1_score(y_true, y_pred, zero_division=0),                # score F1
        "confusion": confusion_matrix(y_true, y_pred).tolist()          # matrice de confusion convertie en liste
    }

# Fonction principale pour entraîner plusieurs modèles et les tester
def entrainer_et_tester(path="data/etudiants.csv"):
    """
    - Charge et prépare les données (train/test) via prepare_data()
    - Entraîne plusieurs modèles (Logistic, RF, SVM, KNN)
    - Évalue chaque modèle avec evaluer()
    - Sauvegarde les modèles et l'encodeur
    - Retourne un dictionnaire des résultats
    """
    # Préparation des données : X_train, X_test, y_train, y_test + label encoder
    X_train, X_test, y_train, y_test, le = prepare_data(path)
    
    results = {}  # dictionnaire pour stocker les résultats

    # 1️⃣ Régression Logistique
    log = LogisticRegression(max_iter=1000)  # création du modèle
    log.fit(X_train, y_train)                # entraînement
    p = log.predict(X_test)                  # prédictions sur le test
    results['logistic'] = evaluer(y_test, p) # évaluation

    # 2️⃣ Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    p = rf.predict(X_test)
    results['random_forest'] = evaluer(y_test, p)

    # 3️⃣ SVM (Support Vector Machine)
    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X_train, y_train)
    p = svm.predict(X_test)
    results['svm'] = evaluer(y_test, p)

    # 4️⃣ KNN (K-Nearest Neighbors)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    p = knn.predict(X_test)
    results['knn'] = evaluer(y_test, p)

    # 🔹 Sauvegarde des modèles entraînés
    joblib.dump(rf, "models/random_forest.pkl")
    joblib.dump(log, "models/logistic.pkl")
    joblib.dump(svm, "models/svm.pkl")
    joblib.dump(knn, "models/knn.pkl")
    
    # 🔹 Sauvegarde de l'encodeur de labels
    joblib.dump(le, "models/label_encoders.pkl")
    
    return results  # retourne les résultats d'évaluation pour chaque modèle

# Bloc principal : exécuté uniquement si le script est lancé directement
if __name__ == "__main__":
    res = entrainer_et_tester()  # entraînement et test
    import json
    print(json.dumps(res, indent=2))  # affichage joli des résultats en JSON
