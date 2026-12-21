import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
TARGET = "Potability"

def main():
    raw = "data/raw/water_potability.csv"
    if not os.path.exists(raw):
        raise FileNotFoundError(f"Dataset absent : {raw}. Ajoutez le CSV Kaggle à cet emplacement.")
    df = pd.read_csv(raw)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Colonnes manquantes : {missing}")
    df = df[required].dropna(subset=[TARGET]).copy()
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    with open("params.yaml", encoding="utf-8") as f: params = yaml.safe_load(f)
    train, test = train_test_split(df, test_size=params["test_size"], random_state=params["random_state"], stratify=df[TARGET])
    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("PREPARATION TERMINEE")
    print(f"Données : {len(df)} | Train : {len(train)} | Test : {len(test)}")
    print(f"Valeurs manquantes restantes : {int(df[FEATURES].isna().sum().sum())}")

if __name__ == "__main__": main()
