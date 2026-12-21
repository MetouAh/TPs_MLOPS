# TP 5 — Service d'inférence ML avec FastAPI et Docker

## Objectif

Déployer un modèle de Machine Learning enregistré dans MLflow Model Registry sous forme d'une API REST conteneurisée avec Docker et Docker Compose.

## Technologies utilisées

- Python 3.13
- Scikit-learn
- MLflow
- FastAPI
- Uvicorn
- Docker
- Docker Compose

## Modèle

- Dataset : Breast Cancer Wisconsin
- Algorithme : Logistic Regression
- Prétraitement : StandardScaler
- Nombre de caractéristiques : 30
- Nom : Breast Cancer Classifier
- Alias : champion
- Version source : 3
- Version dans le registre Docker : 1

## Architecture

Le service est composé de deux conteneurs :

- MLflow : gestion du registre et stockage des modèles.
- FastAPI : chargement du modèle champion et prédiction.

Les données MLflow sont conservées dans des volumes Docker persistants.

## Démarrage

```bash
docker compose build
docker compose up -d mlflow
python import_model.py
docker compose up -d api
docker compose ps
```

Le script import_model.py nécessite le projet TP 4 et ses artefacts locaux ainsi que les dépendances Python installées. Il permet d'importer le modèle existant sans réentraînement.

## Endpoints

| Méthode | Endpoint | Description |
|---|---|---|
| GET | / | Accueil |
| GET | /health | Disponibilité du modèle |
| POST | /predict | Prédiction |
| GET | /docs | Documentation Swagger |

## Résultats expérimentaux

- Prédiction : 0
- Classe : malignant
- Probabilité : 0.9999999999999479
- Latence observée : 239.832 ms
- Validation des entrées invalides en local : HTTP 422
- Déploiement Docker : réussi

## Interfaces

- MLflow : http://localhost:5000
- FastAPI : http://localhost:8000
- Swagger : http://localhost:8000/docs

## Conclusion

Ce TP a permis d'industrialiser le déploiement d'un modèle de Machine Learning en combinant MLflow Model Registry, FastAPI et Docker Compose. Le service assure le chargement du modèle champion, la validation des données d'entrée et la réalisation de prédictions via une API REST.

Ce projet est destiné à un usage pédagogique et non au diagnostic médical.