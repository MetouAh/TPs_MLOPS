# TP 7 — Pipeline MLOps automatisé de bout en bout

## 1. Introduction

Ce projet présente une chaîne MLOps complète permettant d'automatiser la préparation des données, l'entraînement, l'évaluation, le versionnement, le déploiement et la surveillance d'un modèle de Machine Learning.

Le cas d'étude repose sur la classification des tumeurs mammaires à partir du dataset Breast Cancer Wisconsin.

## 2. Objectifs

- Garantir la reproductibilité du pipeline ML.
- Automatiser les tests et la validation du modèle.
- Assurer la traçabilité des expériences.
- Versionner et promouvoir les modèles.
- Déployer un service d'inférence conteneurisé.
- Surveiller les performances du service et les dérives des données.
- Mettre en place un mécanisme de retour arrière.

## 3. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Développement et orchestration |
| Scikit-learn | Entraînement du modèle |
| Pandas et NumPy | Traitement des données |
| Git et GitHub | Versionnement du code |
| DVC | Reproductibilité du pipeline |
| Pytest | Tests automatiques |
| GitHub Actions | Intégration continue |
| MLflow | Suivi et registre des modèles |
| FastAPI | API d'inférence |
| Docker Compose | Déploiement des services |
| Prometheus | Monitoring |
| SciPy | Détection du Data Drift |

## 4. Architecture

Données → Préparation → Entraînement → Évaluation → Tests → MLflow Model Registry → Déploiement Docker → Monitoring.

Le pipeline est orchestré par le fichier pipeline.py.

## 5. Installation

Prérequis :

- Python 3.13
- Git
- Docker Desktop
- Docker Compose

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

## 6. Exécution automatique

```bash
python pipeline.py
```

Cette commande réalise les opérations suivantes :

1. Reproduction du pipeline DVC.
2. Exécution des tests Pytest.
3. Validation des performances du modèle.
4. Construction des images Docker.
5. Démarrage de MLflow.
6. Enregistrement du modèle candidat.
7. Promotion du modèle champion.
8. Déploiement de FastAPI.
9. Tests du service d'inférence.
10. Vérification de Prometheus.
11. Détection des dérives des données.

## 7. Données et modèle

- Dataset : Breast Cancer Wisconsin.
- Nombre d'observations : 569.
- Nombre de variables explicatives : 30.
- Données d'entraînement : 455 observations.
- Données de test : 114 observations.
- Algorithme : Logistic Regression.
- Prétraitement : StandardScaler.
- Random state : 42.
- Seuil minimal de validation F1 : 0,90.

## 8. Résultats expérimentaux

| Indicateur | Résultat |
|---|---:|
| Accuracy | 96,49 % |
| Precision | 97,22 % |
| Recall | 97,22 % |
| F1-score | 97,22 % |
| Tests automatiques | 6/6 |
| Version champion lors de la démonstration | 2 |
| Latence de prédiction observée | 27,053 ms |
| Variables avec dérive | 3/30 |
| Taux de dérive | 10 % |

Le modèle satisfait au seuil de validation défini.

## 9. Interfaces

| Service | Adresse |
|---|---|
| MLflow | http://localhost:5002 |
| FastAPI Swagger | http://localhost:8002/docs |
| Health | http://localhost:8002/health |
| Metrics | http://localhost:8002/metrics |
| Prometheus | http://localhost:9091 |
| Targets | http://localhost:9091/targets |
| Alertes | http://localhost:9091/alerts |

## 10. Monitoring et Data Drift

Le service expose des métriques permettant de surveiller :

- Le nombre de requêtes.
- La latence.
- Les erreurs HTTP.
- La disponibilité du service.
- Le nombre de prédictions réussies.

Le test de Kolmogorov-Smirnov permet d'identifier les dérives simulées.

| Variable | Variation simulée | Dérive |
|---|---:|---|
| Mean radius | +30 % | Oui |
| Mean texture | +25 % | Oui |
| Mean area | +40 % | Oui |

Le rapport est enregistré dans reports/drift_report.csv.

## 11. Sécurité et gouvernance

Les mesures mises en place comprennent :

- Validation des données d'entrée.
- Contrôle des performances avant promotion.
- Tests automatiques bloquants.
- Versionnement des modèles.
- Configuration externalisée.
- Dépendances Python avec versions définies.
- Exclusion du fichier .env du dépôt Git.
- Exposition locale des ports Docker.
- Journalisation structurée des requêtes.
- Mécanisme de rollback en cas d'échec du déploiement.

## 12. Reproductibilité et traçabilité

DVC assure le suivi des dépendances et des artefacts du pipeline.

MLflow conserve les paramètres, les métriques, les modèles et les fichiers de configuration associés aux expériences.

Git permet de conserver l'historique des modifications du code source.

## 13. Commandes utiles

```bash
python -m dvc repro
python -m dvc dag
python -m dvc metrics show
python -m pytest tests/ -v
docker compose ps
docker compose logs api
python drift_detection.py
```

Arrêter les services sans supprimer les volumes :

```bash
docker compose stop
```

## 14. Limites et perspectives

Ce projet constitue un prototype pédagogique et non un dispositif médical validé.

Les dérives sont simulées à partir des données de référence. Elles ne prouvent pas une dégradation des performances du modèle.

Le mécanisme de rollback est implémenté, mais son scénario d'échec reste à tester.

L'exécution distante de GitHub Actions reste à vérifier après publication.

Le stockage distant DVC, l'authentification, l'analyse des vulnérabilités et le déploiement sans interruption constituent des améliorations possibles.

## 15. Conclusion

Ce projet démontre la mise en œuvre d'une chaîne MLOps automatisée, reproductible et observable, intégrant les principales étapes du cycle de vie d'un modèle de Machine Learning.

Résultat de la démonstration :

PIPELINE COMPLETED SUCCESSFULLY
