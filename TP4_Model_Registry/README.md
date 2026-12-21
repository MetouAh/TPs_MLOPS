# TP 4 — MLflow Model Registry

## Exécution
1. Activer l'environnement virtuel depuis `mlops-tps/` et installer `requirements.txt`.
2. Entraîner et enregistrer (Version 1) : `python train_register.py`
3. Valider et attribuer `candidate` : `python validate_model.py`
4. Promouvoir vers `champion` : `python promote_model.py`
5. Modifier `c_value` (ex. `0.5` ou `5.0`) dans `train_register.py`, relancer `train_register.py` (Version 2) puis `validate_model.py` et `promote_model.py`.
6. Visualiser : `mlflow ui --backend-store-uri sqlite:///mlflow.db`