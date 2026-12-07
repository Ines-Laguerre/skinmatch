# ADR 005 — Jeux de données d'entraînement versionnés dans Git

- **Statut :** accepté
- **Date :** 7 décembre 2026

## Contexte

Les modèles sont entraînés sur des jeux publics Kaggle (images de peau, catalogues de produits) et sur des images générées avec Gemini. Le projet a changé de machine en cours de route : l'entraînement et la construction de l'index des produits doivent pouvoir être relancés depuis un simple clone. La règle générale du projet est de ne mettre ni poids ni données dans Git.

## Décision

Les données d'entraînement (`data/raw/`, `data/processed/`) restent versionnées dans le dépôt : environ 13 000 fichiers, 140 Mo.

Les poids des modèles ne sont pas dans Git : ils sont sur le dépôt de modèles Hugging Face (ADR 004). Les photos des utilisateurs ne sont jamais dans Git : elles sont dans S3, avec consentement (ADR 002).

## Raisons

- **Aucune donnée personnelle :** jeux publics sous licence Kaggle et images générées ; pas de photo d'utilisateur.
- **Reproductibilité immédiate :** `git clone` puis `uv run python oily/train.py` suffisent, sans compte Kaggle ni téléchargement manuel.
- **Données figées :** le découpage train / validation / test dépend de la liste triée des fichiers ; versionner les fichiers garantit le même jeu de test d'une machine à l'autre, ce qui rend les comparaisons entre modèles valables.

## Alternatives écartées

| Option | Raison de l'écarter |
|---|---|
| DVC avec stockage S3 | Outil et identifiants supplémentaires pour un volume (140 Mo) que Git supporte ; à reconsidérer si les données grossissent. |
| Téléchargement depuis Kaggle par script | Les images générées n'existent pas sur Kaggle, et les jeux Kaggle peuvent changer ou disparaître. |
| Git LFS | Quota gratuit de GitHub limité ; pas de gain à ce volume. |

## Conséquences et limites

- Le clone est plus lourd (environ 140 Mo de données).
- Les nouvelles photos collectées en production ne rejoignent pas le dépôt : elles restent dans S3 et ne sont ajoutées qu'au moment du réentraînement (`--extra-data-dir`).
- Au-delà de quelques centaines de Mo, ou avec des données personnelles, il faudrait passer à DVC ou à un stockage objet.
