Projet réalisé par Yohann Bogaert  
Module : **Techniques d’Apprentissage Artificiel**

# Projet de Machine Learning  
## Prédiction du Résultat d’un Match de Football (Classification)

Ce projt consiste à construire un pipeline complet de machine learning permettant de **prédire l’issue d’un match de football** (victoire, nul, défaite ou binaire selon la version du modèle) en utilisant un dataset unique contenant l’historique des matchs, les scores, les équipes, la date, la compétition, le pays, ainsi que des indicateurs calculés comme la forme récente ou les points accumulés.

L'exécution du pipeline complet se fait via le script principal : python main.py


# 1. Objectifs du projet

- Charger un dataset brut contenant tous les matchs.
- Effectuer un prétraitement (conversion des scores, dates, nettoyage…).
- Construire des variables explicatives pertinentes :
  - points accumulés par équipe avant le match,
  - forme récente (points des 5 derniers matchs),
  - points de l’adversaire,
  - saison, pays, compétition, etc.
- Construire un pipeline sklearn incluant :
  - StandardScaler pour les variables numériques,
  - OneHotEncoder pour les variables catégorielles,
  - RandomForestClassifier comme modèle principal.
- Entraîner et comparer **4 versions du modèle** :
  1. Version 1 — Avec fuite de données (baseline, volontairement erronée)
  2. Version 2 — Sans fuite
  3. Version 3 — Ajout de la forme récente + classification binaire
  4. Version 4 — Validation temporelle (simulation condition réelle)
- Visualiser :
  - Matrices de confusion
  - Courbe ROC pour la version finale
  - Importance des variables



# 2. Architecture du projet

Dosssier/
│
├── main.py                    # Script principal : exécute tout le pipeline
├── README.md
├── requirements.txt
│
├── data/
│   └── Full_Dataset.csv   # Dataset brut utilisé par le pipeline
│
├── models/
│   └── model_random_forest.pkl  # Modèle sauvegardé automatiquement
│
├── reports/
│   └── figures/
│       ├── confusion_matrix_v1.png
│       ├── confusion_matrix_v2.png
|       ├── confusion_matrix_v3.png
|       ├── confusion_matrix_v4.png
│       └── roc_curve_v4.png
│
└── mon_projet_ml/
    ├── config.py             # Variables globales (paths, noms de modèles)
    ├── dataset.py            # Chargement du dataset brut
    ├── features.py           # Prétraitements + feature engineering
    ├── plots.py              # Graphiques (ROC, matrices de confusion)
    │
    └── modeling/
        ├── train.py          # Pipeline, entraînement, importance des features
        └── predict.py        # Chargement modèle + prédictions


# 3. Exécution du projet
### 3.1 Installer les dépendances
pip install -r requirements.txt

### 3.2 Lancer le pipeline complet
Depuis la racine du projet :
  python main.py


L’exécution produira :

- affichage des performances des 4 versions,
- matrice de confusion de chaque version,
- importance des variables,
- courbe ROC finale (version 4),
- sauvegarde automatique du modèle entraîné dans `/models/`.


# 4. Fonctionnement détaillé du pipeline

## 4.1 Chargement des données  
Le fichier `dataset.py` contient :
- `load_dataset()` pour charger `Full_Dataset.csv`

## 4.2 Prétraitement (`features.py`)
- conversion des scores,
- calcul du résultat (1 / 0 / -1),
- tri chronologique,
- création des points cumulés,
- création de la forme récente (5 derniers matchs),
- generation de `result_binary` pour la version 3 et 4.

## 4.3 Pipeline machine learning (`train.py`)
- normalisation des variables numériques,
- encodage One-Hot des catégories,
- RandomForestClassifier (300 arbres, class_weight="balanced"),
- affichage Accuracy + Classification Report,
- calcul importance des variables,
- **sauvegarde automatique du modèle**.

## 4.4 Visualisation (`plots.py`)
- Matrice de confusion via `ConfusionMatrixDisplay`
- Courbe ROC (version finale)

# 5. Versions du modèle
**V1** : Modèle avec fuite volontaire pour analyser les erreurs méthodologiques
**V2** : Modèle corrigé et cohérent 
**V3** : Ajout d’indicateurs de forme récente + classification binaire
**V4** : Validation temporelle (simulation de vraie prédiction future)



# 6. Résultats
Les résultats varient selon le dataset mais les tendances observées sont :

- Le modèle V1 est trompeur car il contient une fuite.
- Les modèles V2–V3 sont méthodologiquement corrects.
- La validation temporelle (V4) est la méthode la plus réaliste.
- Les variables les plus importantes sont :
  - les points avant match,
  - la forme récente (last5_points),
  - la saison,
  - le pays,
  - la compétition,
  - le lieu (domicile / extérieur).