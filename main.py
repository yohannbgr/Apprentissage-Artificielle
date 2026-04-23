import pandas as pd
from mon_projet_ml.dataset import load_dataset
from mon_projet_ml.features import (
    prepare_scores, create_result_variable, sort_matches, compute_team_history
)
from mon_projet_ml.modeling.train import (
    train_and_evaluate, get_feature_importance
)
from mon_projet_ml.plots import plot_confusion_matrix, plot_roc_curve

from sklearn.model_selection import train_test_split
import numpy as np

# ===========================
# 1) Chargement et Préparation
# ===========================

df = load_dataset()
df = prepare_scores(df)
df = create_result_variable(df)
df = sort_matches(df)
df = compute_team_history(df)

print("\nDataset loaded and preprocessed.")
print(df.head())

# ===========================
# 2) VERSION 1 — Avec fuite
# ===========================

features_v1 = ["Team_Points", "Opponent_Points", "season",
               "Location", "Country", "Competition"]

num_features_v1 = ["Team_Points", "Opponent_Points", "season"]
cat_features_v1 = ["Location", "Country", "Competition"]

X = df[features_v1].dropna()
y = df.loc[X.index, "result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)

print("\n=== Version 1 — Avec Fuite ===")
model_v1 = train_and_evaluate(X_train, y_train, X_test, y_test,
                              num_features_v1, cat_features_v1,
                              title="Version 1 — Avec fuite")

get_feature_importance(model_v1, num_features_v1, cat_features_v1)

plot_confusion_matrix(
    model_v1, X_test, y_test,
    title="Matrice de confusion - Version 1",
    filename="confusion_matrix_v1.png"
)


# ===========================
# 3) VERSION 2 — Sans fuite
# ===========================

features_v2 = [
    "points_before", "opponent_points_before",
    "season", "Location", "Country", "Competition"
]

num_features_v2 = ["points_before", "opponent_points_before", "season"]
cat_features_v2 = ["Location", "Country", "Competition"]

X = df[features_v2].dropna()
y = df.loc[X.index, "result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)

print("\n=== Version 2 — Sans Fuite ===")
model_v2 = train_and_evaluate(X_train, y_train, X_test, y_test,
                              num_features_v2, cat_features_v2,
                              title="Version 2 — Sans fuite")

get_feature_importance(model_v2, num_features_v2, cat_features_v2)

plot_confusion_matrix(
    model_v2, X_test, y_test,
    title="Matrice de confusion - Version 2",
    filename="confusion_matrix_v2.png"
)


# =========================================
# 4) VERSION 3 — Forme récente + Binaire
# =========================================

df["result_binary"] = df["result"].apply(lambda x: 1 if x == 1 else 0)

features_v3 = [
    "points_before", "opponent_points_before",
    "last5_points", "opponent_last5_points",
    "season", "Location", "Country", "Competition"
]

num_features_v3 = ["points_before", "opponent_points_before",
                   "last5_points", "opponent_last5_points", "season"]
cat_features_v3 = ["Location", "Country", "Competition"]

X = df[features_v3].dropna()
y = df.loc[X.index, "result_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)

print("\n=== Version 3 — Forme récente + Binaire ===")
model_v3 = train_and_evaluate(X_train, y_train, X_test, y_test,
                              num_features_v3, cat_features_v3,
                              title="Version 3 — Forme récente + Binaire")

get_feature_importance(model_v3, num_features_v3, cat_features_v3)

plot_confusion_matrix(
    model_v3, X_test, y_test,
    title="Matrice de confusion - Version 3",
    filename="confusion_matrix_v3.png"
)

# =========================================
# 5) VERSION 4 — Validation temporelle
# =========================================

train_df = df[df["season"] <= 2015]
test_df = df[df["season"] > 2015]

X_train = train_df[features_v3]
y_train = train_df["result_binary"]

X_test = test_df[features_v3]
y_test = test_df["result_binary"]

print("\n=== Version 4 — Validation temporelle ===")
model_v4 = train_and_evaluate(X_train, y_train, X_test, y_test,
                              num_features_v3, cat_features_v3,
                              title="Version 4 — Validation temporelle")

get_feature_importance(model_v4, num_features_v3, cat_features_v3)

print("\n== ROC Curve for Version 4 ==")
plot_roc_curve(model_v4, X_test, y_test)

plot_confusion_matrix(
    model_v4, X_test, y_test,
    title="Matrice de confusion - Version 4",
    filename="confusion_matrix_v4.png"
)

plot_roc_curve(
    model_v4, X_test, y_test,
    filename="roc_curve_v4.png"
)
