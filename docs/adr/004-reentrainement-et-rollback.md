# ADR 004 — Réentraînement par Airflow, promotion humaine et rollback par étiquette

- **Statut :** accepté
- **Date :** 4 décembre 2026

## Contexte

Le modèle de type de peau doit pouvoir être réentraîné automatiquement à partir des photos labellisées par les utilisateurs (avec leur consentement, ADR 002), comparé à la version en production, tracé dans MLflow, et il faut pouvoir revenir à une version précédente. Le monitoring (ADR 003) indique déjà combien de photos sont disponibles. Le poste de développement est un Mac M1 de 8 Go ; il n'y a pas de budget pour un orchestrateur ou un GPU hébergé.

## Décision

### Orchestration

**Airflow 3, installé nativement sur le Mac** (`uv tool install apache-airflow`, lancé par `airflow/start.sh`). Le DAG `retrain_oily` (`airflow/dags/retrain_oily.py`) ne contient aucune logique : chaque tâche lance une commande du projet dans l'environnement uv du dépôt.

| Tâche | Commande | Rôle |
|---|---|---|
| `check` | `retraining.cli check` | Lit `GET /monitoring` du logger ; continue si au moins 5 nouvelles photos, sinon la tâche sort avec le code 99 et le run est « skipped » |
| `download` | `retraining.cli download` | Télécharge `images/<label>/` depuis S3 |
| `train` | `oily/train.py --extra-data-dir … --unfreeze-blocks 2` | Réentraîne avec les hyperparamètres retenus au tuning ; les nouvelles photos vont dans le train uniquement ; MLflow enregistre la version avec l'alias `challenger` |
| `compare` | `retraining.cli compare` | Compare le F1 pondéré du challenger et du champion **sur le même jeu de test figé** ; trace la décision sur la version MLflow |
| `publish` | `retraining.cli publish` | Si le challenger est strictement meilleur : publie ses poids sur le Hub avec l'étiquette suivante (`vN`) ; sinon « skipped » |
| `mark_done` | `retraining.cli mark-done` | Écrit `retraining/state.json` dans S3 : les photos antérieures ne compteront plus comme nouvelles |

**Déclencheurs :** chaque jour (`@daily`), et à la main depuis l'interface Airflow, avec un paramètre `force` qui entraîne sous le seuil et publie même un challenger qui n'est pas meilleur (démonstration).

`mark_done` tourne après un `publish` sauté (les photos ont servi), mais pas après un `check` sauté (règle `none_failed_min_one_success`) : sans cela, un réentraînement aurait lieu chaque jour avec les mêmes photos, ou la date serait avancée sans entraînement.

### Publication et promotion

- **Publier n'est pas mettre en production.** Chaque version publiée est une étiquette immuable (`v1`, `v2`, `v3`…) du dépôt de modèles `InesLgr/glowup-models`. L'API oily sert l'étiquette indiquée par sa variable `MODEL_REVISION`.
- **La promotion est une décision humaine** : `uv run --env-file .env python -m retraining.promote --tag vN` change `MODEL_REVISION` sur le Space oily (redémarrage d'environ 2 minutes) et déplace l'alias MLflow `champion` sur la version correspondante (tag de version `hub_tag`).
- **Le rollback est une promotion vers une étiquette plus ancienne**, par la même commande. Aucune image n'est reconstruite ; les anciens poids restent disponibles sur le Hub.

### Champion initial

Le modèle v1 (notebook du demoday) ne peut pas servir de base de comparaison : 97 des 138 images de notre jeu de test figé, et 95 des 137 images de validation, faisaient partie de son entraînement (découpage non trié, différent d'une machine à l'autre). Son F1 sur ce jeu serait surévalué. Le champion de départ est donc la version 4 du registre MLflow, entraînée par `oily/train.py` (tuning : lr 1e-3, 2 blocs dégelés ; F1 pondéré de test 0,978), publiée en `v2` et mise en production le 4 décembre. La référence du monitoring (`logger/reference.csv`) a été recalculée avec ce modèle.

### Accès S3 depuis Airflow

Airflow lit les photos et écrit `state.json` avec la clé IAM du logger, chargée depuis `.env`. C'est une exception à la règle « seul le logger détient les identifiants AWS » (ADR 002), acceptée parce qu'Airflow tourne sur le poste de l'administratrice, jamais en production publique. Les droits de cette clé restent limités au bucket.

## Alternatives écartées

| Option | Raison de l'écarter |
|---|---|
| Airflow dans Docker (docker compose officiel) | 4 à 5 conteneurs pour 8 Go de RAM partagés avec l'entraînement, et pas d'accès au GPU Apple (MPS) depuis Docker : l'entraînement passerait de quelques minutes à environ 40 minutes sur CPU. |
| Airflow ou orchestrateur hébergé (Astronomer, MWAA, Composer) | Payant, et l'entraînement aurait besoin d'une machine dédiée. |
| Déploiement automatique du challenger s'il est meilleur | Le jeu de test (138 images) est trop petit : un écart de 1 à 2 points de F1 correspond à 1 ou 2 images et n'est pas significatif. Un humain regarde la matrice de confusion avant de promouvoir. |
| Rollback par tag d'image Docker | Les Spaces reconstruisent l'image depuis le code ; changer de poids sans rebuild est plus rapide et ne touche pas au code. |
| `PythonOperator` qui importe `retraining/` | L'environnement Python d'Airflow n'a ni PyTorch ni MLflow ; mélanger les dépendances créerait des conflits de versions. |

## Conséquences et limites

- **Le réentraînement ne tourne que lorsque le Mac est allumé** et Airflow lancé : acceptable pour la démonstration, à déplacer sur une machine dédiée (ou un orchestrateur hébergé avec un worker GPU) pour un vrai produit.
- **Seuil de 5 photos :** valeur de démonstration ; un réentraînement utile en demanderait plutôt une cinquantaine (cible du demoday).
- **Le registre MLflow est local** (`mlflow.db`, `mlruns/`), non partagé : le Hub fait foi pour les poids, MLflow pour l'historique des expériences.
- **Seul le modèle de type de peau est couvert.** Le modèle d'acné réutiliserait le même code avec un autre nom de modèle et un autre chemin de poids.
- **Comparaison sur un seul critère** (F1 pondéré global) : une régression sur une classe pourrait passer inaperçue si le F1 global monte ; d'où la vérification humaine avant promotion.
