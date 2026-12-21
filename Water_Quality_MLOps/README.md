# Water Quality Prediction — projet MLOps débutant

Projet académique Bachelor IA & Data : prédire la potabilité de l'eau (`Potability`: 1 = potable, 0 = non potable) à partir de 9 mesures.

## Dataset
Utiliser le dataset public Kaggle **Water Potability** (`water_potability.csv`, 3 276 lignes). Télécharger le CSV depuis Kaggle (rechercher « Water Potability ») puis le placer dans `data/raw/water_potability.csv`. Le dataset n'est pas inclus dans cette archive.

Variables : `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`. Cible : `Potability`.

## Installation Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Git + DVC (ordre à respecter)
```powershell
git init
git add .
git commit -m "Initialisation du projet"
dvc init
git add .dvc .dvcignore
git commit -m "Initialisation DVC"
```
Après avoir ajouté le CSV :
```powershell
dvc add data/raw/water_potability.csv
git add data/raw/water_potability.csv.dvc .gitignore
git commit -m "Versionner le dataset"
mkdir C:\dvc-storage
dvc remote add -d storage C:\dvc-storage
git add .dvc/config
git commit -m "Configurer le remote DVC"
dvc push
```

## Pipeline
```powershell
dvc dag
dvc repro
dvc metrics show
dvc plots show
dvc push
```
- `prepare` : contrôle des colonnes, suppression des cibles absentes, imputation médiane, séparation stratifiée 80/20.
- `train` : compare Decision Tree et Random Forest, suit les essais avec MLflow et sauvegarde le meilleur modèle selon le F1 sur le train.
- `evaluate` : évalue sur le jeu test et crée JSON + matrice de confusion.

## API et tests
```powershell
uvicorn src.api:app --reload
pytest -q
```
Documentation API : http://127.0.0.1:8000/docs. L'API expose `POST /predict`.

## Collaboration GitHub
```powershell
git checkout -b feature/pipeline
git add .
git commit -m "Ajout du pipeline MLOps"
git remote add origin <URL_DU_DEPOT>
git push -u origin feature/pipeline
```
Ouvrir ensuite une Pull Request. GitHub Actions exécute les tests.

## Arborescence
`data/raw` → `data/processed` → `models` → `reports`, avec les scripts `src/prepare.py`, `src/train.py`, `src/evaluate.py` et l'API `src/api.py`.

**Limite :** ce modèle est pédagogique. Une prédiction ne remplace jamais une analyse réglementaire en laboratoire.
