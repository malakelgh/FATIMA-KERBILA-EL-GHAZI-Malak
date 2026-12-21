import os, json
import joblib, pandas as pd, mlflow, yaml
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
TARGET = "Potability"

def main():
    train = pd.read_csv("data/processed/train.csv")
    X, y = train[FEATURES], train[TARGET]
    with open("params.yaml", encoding="utf-8") as f: p = yaml.safe_load(f)
    candidates = {"DecisionTree": DecisionTreeClassifier(max_depth=p["model"]["max_depth"], random_state=p["random_state"]), "RandomForest": RandomForestClassifier(n_estimators=p["model"]["n_estimators"], max_depth=p["model"]["max_depth"], random_state=p["random_state"], class_weight="balanced")}
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Water_Quality_Prediction")

    best_score, best_name, best_model = -1, None, None
    for name, estimator in candidates.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        with mlflow.start_run(run_name=name):
            pipe.fit(X, y)
            score = f1_score(y, pipe.predict(X), zero_division=0)
            mlflow.log_param("model", name); mlflow.log_metric("train_f1", score)
            print(f"{name}: F1 train = {score:.3f}")
            if score > best_score: best_score, best_name, best_model = score, name, pipe
    os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
    joblib.dump(best_model, "models/model.joblib")
    with open("reports/best_model.json", "w", encoding="utf-8") as f: json.dump({"best_model": best_name, "train_f1": round(best_score, 4)}, f, indent=4)
    print(f"Meilleur modèle : {best_name} | sauvegardé dans models/model.joblib")

if __name__ == "__main__": main()
