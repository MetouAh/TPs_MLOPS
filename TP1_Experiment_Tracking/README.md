# TP 1 - ML Experiment Tracking

## Objectif
Industrialisation d'un projet ML et suivi des experiences avec MLflow.

## Dataset
Iris - Scikit-learn.

## Modele
Random Forest Classifier.

## Installation
pip install -r requirements.txt

## Entrainement
python src/train.py --n-estimators 50 --max-depth 3
python src/train.py --n-estimators 100 --max-depth 5
python src/train.py --n-estimators 200 --max-depth 10

## Interface MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Metriques
- Accuracy
- F1-score

## Resultats
Trois experiences reussies avec enregistrement des
parametres, metriques et modeles.
