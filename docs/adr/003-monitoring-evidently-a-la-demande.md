# ADR 003 — Monitoring Evidently calculé à la demande par le logger

- **Statut :** accepté
- **Date :** 4 décembre 2026

## Contexte

Il faut suivre en production la performance du modèle de type de peau **et** la dérive des données, avec une alerte quand un seuil est franchi, puis s'en servir pour déclencher le réentraînement. Les prédictions (avec statistiques de la photo reçue) et les feedbacks sont déjà dans S3 (ADR 002). Seul le logger y a accès. Airflow tourne en local.

## Décision

1. **Le logger expose `GET /monitoring?days=N`** : il lit les logs de la période dans S3 et appelle `logger/monitoring.py` (Evidently + règles d'alerte).
2. **La page Monitoring de Streamlit** affiche alertes, indicateurs et rapport Evidently. C'est le canal d'alerte de la démonstration : il est visible en production, sans service tiers ni adresse e-mail.
3. **Airflow appellera la même route** (sans rapport HTML) pour décider du réentraînement.

### Référence

`logger/reference.csv` : statistiques d'image et prédictions du modèle servi sur les images de validation et de test (275 images générées, aucune donnée personnelle), produites par `oily/build_reference.py`.

### Indicateurs et seuils

| Indicateur | Type de suivi | Alerte si |
|---|---|---|
| Luminosité, contraste, netteté, couleurs moyennes, classe prédite | dérive des données et des prédictions (Evidently) | au moins 50 % des colonnes en dérive |
| Confiance moyenne | santé du modèle | < 0,6 (référence : 0,97 avec le modèle v2, voir ADR 004) |
| Part de photos avec visage détecté | qualité des entrées | < 80 % (référence : 93 %) |
| Bonnes réponses selon les feedbacks | performance réelle | < 70 %, à partir de 5 feedbacks |
| Photos labellisées disponibles | déclencheur du réentraînement | ≥ 5 |

En dessous de 5 prédictions sur la période, aucune analyse n'est faite.

## Alternatives écartées

| Option | Raison de l'écarter |
|---|---|
| Rapport calculé par un DAG Airflow et déposé dans S3 | Airflow est local : la page publique ne serait à jour que lorsque le poste de développement tourne, et l'alerte ne serait pas visible en direct. |
| Alerte par Slack ou e-mail | Pas d'espace Slack ; refus d'exposer une adresse e-mail personnelle. |

## Conséquences et limites

- **Données de référence générées :** la référence décrit des images Gemini. Les vraies photos (plus sombres, environ 4 fois plus nettes) dériveront presque toujours : c'est la limite principale du modèle, que le monitoring rend visible.
- **Sensibilité au format :** réencoder des PNG en JPEG suffit à faire dériver netteté et couleurs ; le script de trafic simulé envoie donc du PNG.
- **Peu de données :** avec quelques prédictions, les tests (Kolmogorov-Smirnov, chi-deux) sont instables ; le seuil de 50 % des colonnes limite les fausses alertes. Les seuils sont des valeurs de démonstration, à recalibrer avec du trafic réel.
- **Dérive de concept non mesurée directement :** seul le feedback utilisateur renseigne sur la justesse réelle des prédictions.
- **Coût du calcul :** chaque appel relit les logs de la période dans S3 (une lecture par fichier) ; acceptable pour la démonstration, à remplacer par un calcul périodique et un agrégat stocké à plus grande échelle.
- **Image du logger :** Evidently la porte à environ 1,6 Go.
- **Route publique :** `/monitoring` n'expose que des agrégats, aucune photo ni donnée personnelle.
