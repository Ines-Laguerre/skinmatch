# ADR 002 — Journaliser prédictions et feedbacks dans S3 via un service logger

- **Statut :** accepté
- **Date :** 4 décembre 2026

## Contexte

Le monitoring a besoin des prédictions servies (classe, confiance, statistiques de la photo reçue, détection du visage). Le réentraînement a besoin de photos labellisées par les utilisateurs. Ces photos sont des données personnelles (visages) : le RGPD impose consentement, minimisation, durée de conservation limitée et droit à l'effacement.

## Décision

1. **Un service dédié, `logger/`**, est le seul à détenir des accès AWS. Les autres services l'appellent par HTTP ; ils ne connaissent que son URL (`LOGGER_URL`).
2. **Un bucket S3 privé, `glowup-ai-logs-a54cd0`, à Stockholm (`eu-north-1`)** : région imposée par l'offre gratuite AWS, située dans l'Union européenne. Accès public bloqué, chiffrement au repos par défaut.
3. **Un utilisateur IAM `glowup-logger`** limité à ce bucket (écrire, lire, lister, supprimer) : principe du moindre privilège.
4. **Rangement des données :**

   | Préfixe | Contenu |
   |---|---|
   | `predictions/<date>/<id>.json` | prédiction oily, confiance, `face_detected`, statistiques d'image |
   | `feedback/<id>.json` | feedback utilisateur, label corrigé, référence de la photo éventuelle |
   | `images/<dry\|normal\|oily>/<id>.<ext>` | photo, uniquement avec consentement, rangée par label |

   `images/` a la structure attendue par `oily/train.py --extra-data-dir` : le réentraînement n'a qu'à la télécharger.
5. **Envois non bloquants :** l'API oily envoie sa prédiction en tâche de fond, après avoir répondu ; Streamlit et oily n'échouent jamais si le logger est indisponible.

## RGPD

- **Consentement :** la photo n'est envoyée qu'avec la case cochée, et le logger refuse lui-même toute photo sans consentement (erreur 400).
- **Minimisation :** le nom de fichier d'origine est remplacé par `image.<ext>` ; le logger ne reçoit aucune donnée d'identité.
- **Conservation :** une règle de cycle de vie supprime les photos après 90 jours.
- **Effacement :** chaque feedback reçoit une référence affichée à l'utilisateur ; `DELETE /feedback/{id}` supprime le feedback et sa photo.
- **Localisation :** données stockées dans l'Union européenne.

## Alternatives écartées

| Option | Raison de l'écarter |
|---|---|
| Chaque service écrit directement dans S3 | Identifiants AWS dupliqués dans trois services, code S3 dupliqué, surface d'attaque plus large. |
| Dataset Hugging Face | Hébergement hors de l'Union européenne pour des photos de visages. |

## Conséquences et limites

- Les tests remplacent S3 par un faux stockage : aucun appel AWS en CI.
- **Le logger est public et sans authentification :** n'importe qui peut envoyer de faux feedbacks. Un jeton partagé entre services le corrigerait.
- **La référence de suppression est le seul secret :** qui la connaît peut supprimer le feedback. Pas de journal d'audit des suppressions.
- **Perte possible :** une prédiction envoyée en tâche de fond est perdue si le service s'arrête juste après avoir répondu. Acceptable pour du monitoring.
- **Périmètre :** seules les prédictions oily sont journalisées ; le modèle acné ne l'est pas encore.
- **Coût :** quelques centimes par mois pour le volume de la démonstration.
