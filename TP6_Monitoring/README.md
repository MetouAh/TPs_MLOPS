# TP 6 — Monitoring, observabilité et détection de dérive

## Objectif

Instrumenter une API de Machine Learning afin de surveiller sa disponibilité, ses performances et les changements dans les distributions des données.

## Technologies utilisées

- Python
- FastAPI
- MLflow Model Registry
- Docker et Docker Compose
- Prometheus
- NumPy et Pandas
- SciPy et Scikit-learn

## Architecture

Le système repose sur trois conteneurs Docker :

- MLflow : gestion du modèle champion.
- FastAPI : service de prédiction et exposition des métriques.
- Prometheus : collecte des métriques et gestion des règles d'alerte.

## Démarrage du projet

```bash
docker compose build
docker compose up -d mlflow
python import_model.py
docker compose up -d
```

Le script d'importation nécessite le modèle champion et les artefacts du TP 4.

## Interfaces

- MLflow : http://localhost:5001
- FastAPI : http://localhost:8001/docs
- Métriques : http://localhost:8001/metrics
- Prometheus : http://localhost:9090
- Alertes : http://localhost:9090/alerts

## Indicateurs de surveillance

| Indicateur | Description |
|---|---|
| api_requests_total | Nombre de requêtes HTTP |
| api_request_duration_seconds | Durée de traitement |
| ml_predictions_total | Nombre de prédictions réussies |
| up | Disponibilité du service |
| Logs JSON | Traçabilité des requêtes |

## Simulation du Data Drift

```bash
python drift_detection.py
```

Le dataset Breast Cancer comporte 30 variables. Une dérive artificielle est introduite sur trois variables.

La détection repose sur le test de Kolmogorov-Smirnov avec un seuil de significativité de 0,05.

## Résultats du Data Drift

| Variable | Variation | Statistique KS | P-value |
|---|---:|---:|---:|
| Mean radius | +30 % | 0.478032 | 3.258289e-59 |
| Mean texture | +25 % | 0.398946 | 7.810477e-41 |
| Mean area | +40 % | 0.325132 | 5.270480e-27 |

- Variables analysées : 30
- Variables présentant une dérive : 3
- Taux de dérive : 10 %
- Rapport : reports/drift_report.csv

## Résultats des tests de l'API

- Nombre de prédictions testées : 40
- Prédictions réussies : 40
- Taux de réussite des requêtes : 100 %
- Latence minimale de prédiction : 2.193 ms
- Latence maximale de prédiction : 172.899 ms
- Disponibilité après redémarrage : healthy

## Règles d'alerte

| Alerte | Condition | Action recommandée |
|---|---|---|
| APIDown | API indisponible pendant 30 secondes | Vérifier et redémarrer le service |
| HighLatency | P95 supérieur à 500 ms pendant 30 secondes | Analyser les performances |
| HighErrorRate | Erreurs serveur supérieures à 5 % pendant 30 secondes | Examiner les logs |
| Data Drift | P-value inférieure à 0,05 | Investiguer les distributions et les performances |

L'alerte Data Drift est générée par le script Python, indépendamment des alertes Prometheus.

## Procédure d'investigation

1. Vérifier la qualité des nouvelles données.
2. Identifier les variables concernées par la dérive.
3. Rechercher la cause du changement.
4. Évaluer les performances du modèle sur des données récentes étiquetées.
5. Décider si un réentraînement est nécessaire.
6. Valider le nouveau modèle avant sa promotion.
7. Maintenir une possibilité de retour arrière.

## Limites

Les données de production sont simulées à partir des données de référence. Le test statistique constitue une démonstration pédagogique et ne prouve pas une dégradation des performances du modèle.

Les tests de prédiction utilisent une même observation répétée. Ils ne constituent pas une évaluation de la précision du modèle ni un test de charge complet.

## Conclusion

Ce TP démontre l'intégration du monitoring dans une architecture MLOps. Il permet de surveiller le service d'inférence, de détecter des changements dans les données et de définir des procédures d'alerte et d'investigation avant un éventuel réentraînement.