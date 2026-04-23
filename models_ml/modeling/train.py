from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from mon_projet_ml.config import RANDOM_STATE, TEST_SIZE
import pandas as pd
import pickle
from mon_projet_ml.config import MODEL_DIR, MODEL_NAME


# ---------------------------------------
# Construction du pipeline complet
# ---------------------------------------

def build_pipeline(num_features, cat_features):
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ])

    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ))
    ])

    return model


# ---------------------------------------
# Entraînement + évaluation
# ---------------------------------------

def train_and_evaluate(X_train, y_train, X_test, y_test, num_features, cat_features, title="Modèle"):
    model = build_pipeline(num_features, cat_features)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(title)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    with open(MODEL_DIR + MODEL_NAME, "wb") as f:
        pickle.dump(model, f)
    print(f"Modèle sauvegardé dans : {MODEL_DIR + MODEL_NAME}")
    return model


# ---------------------------------------
# Importance des variables
# ---------------------------------------

def get_feature_importance(model, num_features, cat_features, top_n=20):
    rf = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocess"]
    ohe = preprocessor.named_transformers_["cat"]

    cat_names = list(ohe.get_feature_names_out(cat_features))
    feature_names = num_features + cat_names

    importances = rf.feature_importances_

    feat_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    print(feat_importance.head(top_n))

    return feat_importance




