import os, json
import joblib, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

def main():
    test = pd.read_csv("data/processed/test.csv"); model = joblib.load("models/model.joblib")
    X, y = test[FEATURES], test["Potability"]; pred = model.predict(X)
    scores = {"accuracy": round(float(accuracy_score(y, pred)), 4), "precision": round(float(precision_score(y, pred, zero_division=0)), 4), "recall": round(float(recall_score(y, pred, zero_division=0)), 4), "f1_score": round(float(f1_score(y, pred, zero_division=0)), 4)}
    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f: json.dump(scores, f, indent=4)
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["Non potable", "Potable"]).plot()
    plt.title("Matrice de confusion — Water Quality"); plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()
    print("\n===== RESULTATS SUR LE JEU TEST =====")
    for k, v in scores.items(): print(f"{k:12s}: {v:.4f}")
    print("Sorties : reports/metrics.json et reports/confusion_matrix.png")

if __name__ == "__main__": main()
