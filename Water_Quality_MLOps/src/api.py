import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
app = FastAPI(title="Water Quality Prediction API", version="1.0")
class WaterSample(BaseModel):
    ph: float
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float
@app.get("/")
def home(): return {"message": "API de prédiction de la potabilité de l'eau"}
@app.post("/predict")
def predict(sample: WaterSample):
    try: model = joblib.load("models/model.joblib")
    except FileNotFoundError: raise HTTPException(status_code=503, detail="Modèle absent. Exécutez dvc repro d'abord.")
    x = pd.DataFrame([sample.model_dump()]); result = int(model.predict(x)[0])
    return {"potability": result, "interpretation": "Potable selon le modèle" if result == 1 else "Non potable selon le modèle", "warning": "Résultat pédagogique uniquement ; confirmer par analyse en laboratoire."}
