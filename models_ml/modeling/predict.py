import pickle
from mon_projet_ml.config import MODEL_DIR, MODEL_NAME

def load_model():
    with open(MODEL_DIR + MODEL_NAME, "rb") as f:
        model = pickle.load(f)
    return model

def predict(model, X):
    return model.predict(X)
