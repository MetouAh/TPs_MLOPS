# Travaux pratiques MLOps

## nom: Fatimetou Ahmed Mina
## matricule: c34607

## Présentation

Ce dépôt regroupe sept travaux pratiques consacrés à la mise en œuvre des concepts, méthodes et outils du MLOps.

L'objectif est de maîtriser les différentes étapes du cycle de vie d'un modèle de Machine Learning, depuis l'expérimentation jusqu'au déploiement automatisé et à la surveillance.

## Organisation du dépôt

| TP | Intitulé | Technologies principales |
|---|---|---|
| [TP 1](./TP1_Experiment_Tracking) | Industrialisation ML et Experiment Tracking | MLflow, Scikit-learn |
| [TP 2](./TP2_DVC_Pipeline) | Pipeline reproductible | DVC, Python |
| [TP 3](./TP3_CI_CD) | Intégration continue | GitHub Actions, Pytest |
| [TP 4](./TP4_Model_Registry) | Gestion et versionnement des modèles | MLflow Model Registry |
| [TP 5](./TP5_Inference_Service) | Déploiement d'un service d'inférence | FastAPI, Docker |
| [TP 6](./TP6_Monitoring) | Monitoring et Data Drift | Prometheus, SciPy |
| [TP 7](./TP7_Final_Project) | Pipeline MLOps automatisé | DVC, MLflow, FastAPI, Docker, Prometheus |

## Architecture générale

Données → Préparation → Entraînement → Évaluation → Tests → Model Registry → Déploiement → Monitoring.

## Compétences développées

- Suivi et comparaison des expériences ML.
- Versionnement du code et des modèles.
- Reproductibilité des pipelines.
- Automatisation des tests.
- Intégration continue.
- Déploiement de modèles via une API REST.
- Conteneurisation des services.
- Surveillance des performances.
- Détection des dérives des données.
- Orchestration du cycle de vie ML.

## Résultats du projet final

| Indicateur | Résultat |
|---|---:|
| Accuracy | 96,49 % |
| Precision | 97,22 % |
| Recall | 97,22 % |
| F1-score | 97,22 % |
| Tests automatiques | 6/6 réussis |
| Version champion lors de la démonstration | 2 |
| Latence observée | 27,053 ms |
| Variables présentant une dérive simulée | 3/30 |

## Installation

Prérequis :

- Python
- Git
- Docker et Docker Compose

Cloner le dépôt :

```bash
git clone https://github.com/MetouAh/TPs_MLOPS.git
cd TPs_MLOPS
```

Chaque TP possède son propre dossier, ses dépendances et sa documentation.

Les modèles et les artefacts locaux non versionnés doivent être reconstruits à partir des scripts fournis.

## Exécution du projet final

```bash
cd TP7_Final_Project
python -m pip install -r requirements.txt
python pipeline.py
```

## Interfaces du projet final

- MLflow : http://localhost:5002
- FastAPI : http://localhost:8002/docs
- Prometheus : http://localhost:9091

## Intégration continue

Les workflows GitHub Actions sont disponibles dans le dossier `.github/workflows`.

Ils permettent d'automatiser les tests du TP 3 et la validation du pipeline du TP 7.

## Limites

Les projets sont réalisés dans un cadre pédagogique. Les dérives de données sont simulées et les modèles de classification médicale ne constituent pas des outils de diagnostic clinique validés.

## Conclusion

Ces travaux pratiques illustrent la mise en œuvre progressive d'une architecture MLOps reproductible, automatisée, versionnée et observable.
