from fastapi.testclient import TestClient
from src.api import app
client = TestClient(app)
def test_home():
    r = client.get("/"); assert r.status_code == 200
def test_prediction_without_model():
    sample = {"ph": 7.1, "Hardness": 180, "Solids": 15000, "Chloramines": 7, "Sulfate": 330, "Conductivity": 400, "Organic_carbon": 12, "Trihalomethanes": 60, "Turbidity": 4}
    r = client.post("/predict", json=sample); assert r.status_code in [200, 503]
