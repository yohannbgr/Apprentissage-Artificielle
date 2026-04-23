import pandas as pd
from mon_projet_ml.config import DATA_RAW_PATH

# ------------------------------------------------------
# Chargement du dataset complet fourni par l'utilisateur
# ------------------------------------------------------

def load_dataset(filename="Full_Dataset.csv"):
    """
    Charge le dataset brut.
    """
    df = pd.read_csv(DATA_RAW_PATH + filename)
    return df
