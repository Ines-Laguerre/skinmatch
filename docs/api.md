# Documentation des API — GlowUp AI

L'application repose sur quatre API FastAPI, appelées par l'interface Streamlit. Chacune expose sa documentation OpenAPI interactive sur `/docs`.

| Service | Rôle | URL publique | Port local |
|---|---|---|---|
| acne | Détection d'acné (acne / normal) | https://ineslgr-glowup-acne.hf.space | 8001 |
| oily | Type de peau (dry / normal / oily) | https://ineslgr-glowup-oily.hf.space | 8002 |
| product | Recommandation de produit et routine (RAG + LLM) | https://ineslgr-glowup-product.hf.space | 8003 |
| logger | Journalisation S3, feedbacks, monitoring | https://ineslgr-glowup-logger.hf.space | 8004 |

Les exemples utilisent l'URL publique ; en local, remplacer par `http://localhost:<port>`. Au premier appel, un Space en veille peut mettre une à deux minutes à répondre.

Toutes les API exposent `GET /health`, qui renvoie `{"status": "ok"}` quand le service est prêt.

## Codes de retour communs

| Code | Signification |
|---|---|
| 200 | Succès |
| 400 | Entrée invalide : image illisible, label inconnu, image sans consentement… Le champ `detail` donne la raison. |
| 422 | Requête mal formée : champ obligatoire manquant ou de mauvais type (validation Pydantic). |

## API acne — `POST /predict`

Classe une photo de visage en `acne` ou `normal`. Le visage est détecté et recadré (MediaPipe) avant la classification.

**Entrée :** formulaire multipart, champ `file` (image JPEG ou PNG).

```bash
curl -X POST https://ineslgr-glowup-acne.hf.space/predict -F "file=@selfie.jpg"
```

**Sortie :**

```json
{
  "model": "acne_classifier",
  "prediction": "acne",
  "confidence": 0.94,
  "scores": {"acne": 0.94, "normal": 0.06}
}
```

## API oily — `POST /predict`

Classe une photo de visage en `dry`, `normal` ou `oily`. Après la réponse, la prédiction et les statistiques de l'image (luminosité, contraste, netteté, couleurs moyennes) sont envoyées au logger ; l'image elle-même n'est jamais transmise. Un échec du logger n'affecte pas la réponse.

**Entrée :** formulaire multipart, champ `file`.

```bash
curl -X POST https://ineslgr-glowup-oily.hf.space/predict -F "file=@selfie.jpg"
```

**Sortie :**

```json
{
  "model": "oily",
  "prediction": "oily",
  "confidence": 0.97,
  "face_detected": true
}
```

`face_detected` vaut `false` si aucun visage n'a été trouvé : l'image entière est alors classée, et la prédiction est moins fiable.

La version du modèle servie est choisie par la variable `MODEL_REVISION` du Space (étiquette `vN` du dépôt `InesLgr/glowup-models`), voir l'[ADR 004](adr/004-reentrainement-et-rollback.md).

## API product — `POST /recommend`

Recherche dans le catalogue (ChromaDB) le produit le plus adapté au diagnostic et aux préférences, puis fait rédiger une explication et valider une routine matin-soir par un LLM (Groq). Si le LLM est indisponible, la réponse reste valide : l'explication est remplacée par un message par défaut et `routine_validated` vaut `null`.

**Entrée (JSON) :**

| Champ | Type | Valeurs |
|---|---|---|
| `skin_type` | texte | `dry`, `normal`, `oily` |
| `acne` | booléen | |
| `preferences.formulation` | liste | `vegan`, `clean`, `bio` |
| `preferences.origin` | liste | `french` |
| `preferences.product_type` | texte ou `null` | `moisturizer`, `serum`, `cleanser`, `toner`, `mask`, `oil`, `sunscreen`, `exfoliant`, `eye_care` |
| `preferences.price_band` | texte ou `null` | `budget`, `mid`, `premium`, `any` |

Une préférence inconnue est ignorée, pas refusée.

```bash
curl -X POST https://ineslgr-glowup-product.hf.space/recommend \
  -H "Content-Type: application/json" \
  -d '{"skin_type": "oily", "acne": true,
       "preferences": {"formulation": ["vegan"], "origin": [], "product_type": "serum", "price_band": "mid"}}'
```

**Sortie (structure, valeurs illustratives) :**

```json
{
  "product_name": "…",
  "brand": "…",
  "product_type": "serum",
  "price_display": "18€",
  "source": "…",
  "is_french": false,
  "is_vegan": true,
  "is_clean": true,
  "explanation": "Texte rédigé par le LLM…",
  "routine": {
    "matin": [{"etape": "cleanser", "product_name": "…", "brand": "…", "price_display": "…",
               "is_vegan": true, "is_clean": true, "is_main": false}],
    "soir": ["…"]
  },
  "routine_validated": "… (routine revue par le LLM, ou null)"
}
```

La routine du matin comporte les étapes `cleanser`, `toner`, `serum`, `moisturizer` ; celle du soir `cleanser`, `serum`, `moisturizer`. Le produit recommandé y apparaît avec `is_main: true`.

Si aucun produit ne correspond aux filtres : `{"error": "Aucun produit trouvé"}`.

## API logger

Seul service à détenir les identifiants AWS. Il écrit dans le bucket S3 et calcule le monitoring. Voir l'[ADR 002](adr/002-journalisation-s3-via-logger.md) et l'[ADR 003](adr/003-monitoring-evidently-a-la-demande.md).

### `POST /prediction`

Journalise une prédiction (appelé par l'API oily). Écrit `predictions/<date>/<id>.json`.

```bash
curl -X POST https://ineslgr-glowup-logger.hf.space/prediction \
  -H "Content-Type: application/json" \
  -d '{"model": "oily", "prediction": "oily", "confidence": 0.91, "face_detected": true,
       "image_stats": {"brightness": 0.52, "contrast": 0.21, "sharpness": 310.0,
                       "mean_r": 0.55, "mean_g": 0.43, "mean_b": 0.38}}'
```

Sortie : `{"id": "3f2c…"}`.

### `POST /feedback`

Enregistre l'avis de l'utilisateur et, **uniquement avec son consentement**, sa photo labellisée, qui servira au réentraînement.

**Entrée :** formulaire multipart.
- `payload` (texte JSON, obligatoire) : `skin_type_predicted`, `skin_type_correct`, `skin_type_label` (`dry`, `normal` ou `oily`), `acne_predicted`, `image_consent`, et en option `skin_type_confidence`, `acne_correct`, `product_name`, `product_useful`.
- `image` (fichier JPEG ou PNG, facultatif) : refusé avec un code 400 si `image_consent` vaut `false`.

```bash
curl -X POST https://ineslgr-glowup-logger.hf.space/feedback \
  -F 'payload={"skin_type_predicted": "oily", "skin_type_correct": false, "skin_type_label": "dry",
              "acne_predicted": "normal", "image_consent": true}' \
  -F "image=@selfie.jpg"
```

Sortie : `{"id": "8a41…"}`. Cet identifiant est affiché à l'utilisateur : c'est sa référence pour demander la suppression.

### `DELETE /feedback/{id}`

Supprime le feedback et la photo associée (droit à l'effacement, RGPD). Renvoie `404` si l'identifiant est inconnu, `422` s'il n'est pas un UUID.

```bash
curl -X DELETE https://ineslgr-glowup-logger.hf.space/feedback/8a41…
```

### `GET /monitoring`

Compare les prédictions récentes au jeu de référence avec Evidently, et calcule les indicateurs et alertes affichés sur la page Monitoring de l'application. Lu aussi par le DAG de réentraînement.

| Paramètre | Défaut | Rôle |
|---|---|---|
| `days` | 7 | Fenêtre d'analyse, de 1 à 90 jours |
| `html` | `true` | Inclure le rapport Evidently complet (HTML) |

```bash
curl "https://ineslgr-glowup-logger.hf.space/monitoring?days=7&html=false"
```

**Sortie (abrégée) :**

```json
{
  "n_predictions": 20,
  "n_feedbacks": 3,
  "feedback_accuracy": 0.67,
  "labeled_images": 2,
  "retraining_ready": false,
  "enough_data": true,
  "metrics": {"mean_confidence": 0.93, "face_detected_rate": 0.95,
              "prediction_distribution": {"oily": 0.4, "normal": 0.35, "dry": 0.25}},
  "drifted_columns": ["brightness"],
  "alerts": [{"name": "data_drift", "value": 0.714, "threshold": 0.5, "message": "…"}],
  "report_html": null
}
```

- `labeled_images` compte les photos reçues **depuis le dernier réentraînement** ; `retraining_ready` passe à `true` à partir de 5.
- Sous 5 prédictions dans la fenêtre, `enough_data` vaut `false` et aucun test de dérive n'est calculé.
