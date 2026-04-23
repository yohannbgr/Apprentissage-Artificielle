import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import ConfusionMatrixDisplay
from mon_projet_ml.config import REPORTS_DIR

# Créer automatiquement le répertoire si pas présent
os.makedirs(REPORTS_DIR, exist_ok=True)


def plot_confusion_matrix(model, X_test, y_test, title="Confusion Matrix", filename="confusion_matrix.png"):
    disp = ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    disp.plot(cmap="Blues")
    plt.title(title)

    # Sauvegarde
    save_path = os.path.join(REPORTS_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Matrice de confusion sauvegardée : {save_path}")

    plt.show()


from sklearn.metrics import roc_curve, roc_auc_score

def plot_roc_curve(model, X_test, y_test, filename="roc_curve.png"):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Faux positifs")
    plt.ylabel("Vrais positifs")
    plt.title("ROC Curve")
    plt.legend()

    # Sauvegarde
    save_path = os.path.join(REPORTS_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Courbe ROC sauvegardée : {save_path}")

    plt.show()
