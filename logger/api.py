"""API Logger : reçoit prédictions et feedbacks des autres services et les écrit dans S3."""

import logging
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from monitoring import build_monitoring, load_reference, new_image_count
from pydantic import BaseModel, Field, ValidationError
from storage import S3Storage

logger = logging.getLogger(__name__)

app = FastAPI(
    title="GlowUp AI Logger",
    description="Journalise prédictions et feedbacks dans S3 (seul service détenteur des accès AWS).",
)

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
# Écrit par le DAG de réentraînement (retraining/s3_data.py), qui ne partage pas ce code.
RETRAINING_STATE_KEY = "retraining/state.json"
SkinType = Literal["dry", "normal", "oily"]


class PredictionLog(BaseModel):
    model: str = Field(examples=["oily"])
    prediction: str = Field(examples=["oily"])
    confidence: float = Field(ge=0, le=1, examples=[0.91])
    face_detected: bool | None = None
    image_stats: dict[str, float] | None = None


class FeedbackPayload(BaseModel):
    skin_type_predicted: str
    skin_type_confidence: float | None = None
    skin_type_correct: bool
    skin_type_label: SkinType
    acne_predicted: str
    acne_correct: bool | None = None
    product_name: str | None = None
    product_useful: bool | None = None
    image_consent: bool


class Saved(BaseModel):
    id: UUID


@lru_cache
def get_storage() -> S3Storage:
    return S3Storage.from_env()


Storage = Annotated[S3Storage, Depends(get_storage)]


def now() -> datetime:
    return datetime.now(UTC)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/prediction", response_model=Saved, summary="Journaliser une prédiction")
def log_prediction(prediction: PredictionLog, storage: Storage) -> Saved:
    log_id, timestamp = uuid4(), now()
    key = f"predictions/{timestamp:%Y-%m-%d}/{log_id}.json"
    storage.put_json(
        key, {**prediction.model_dump(), "timestamp": timestamp.isoformat()}
    )
    return Saved(id=log_id)


@app.post(
    "/feedback",
    response_model=Saved,
    summary="Journaliser un feedback, avec photo seulement si consentement",
)
async def log_feedback(
    payload: Annotated[str, Form(description="Feedback au format JSON.")],
    storage: Storage,
    image: Annotated[UploadFile | None, File()] = None,
) -> Saved:
    try:
        feedback = FeedbackPayload.model_validate_json(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=400, detail=exc.errors(include_url=False)
        ) from exc
    log_id = uuid4()
    record = {
        **feedback.model_dump(),
        "timestamp": now().isoformat(),
        "image_key": None,
    }
    if image is not None:
        if not feedback.image_consent:
            raise HTTPException(
                status_code=400, detail="Photo refusée : pas de consentement."
            )
        suffix = Path(image.filename or "").suffix.lower()
        if suffix not in IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="Format d'image non accepté.")
        # Rangée par label : directement utilisable par train.py --extra-data-dir.
        record["image_key"] = f"images/{feedback.skin_type_label}/{log_id}{suffix}"
        storage.put_bytes(record["image_key"], await image.read(), IMAGE_TYPES[suffix])
    storage.put_json(f"feedback/{log_id}.json", record)
    return Saved(id=log_id)


@app.delete(
    "/feedback/{feedback_id}", summary="Supprimer un feedback et sa photo (RGPD)"
)
def delete_feedback(feedback_id: UUID, storage: Storage) -> dict[str, str]:
    key = f"feedback/{feedback_id}.json"
    record = storage.get_json(key)
    if record is None:
        raise HTTPException(status_code=404, detail="Feedback introuvable.")
    if record.get("image_key"):
        storage.delete(record["image_key"])
    storage.delete(key)
    logger.info("Feedback %s supprimé", feedback_id)
    return {"deleted": str(feedback_id)}


@lru_cache
def get_reference() -> pd.DataFrame:
    return load_reference()


def read_since(storage: S3Storage, keys: list[str], since: datetime) -> list[dict]:
    records = (storage.get_json(key) for key in keys)
    return [r for r in records if r and datetime.fromisoformat(r["timestamp"]) >= since]


def last_trained_at(storage: S3Storage) -> datetime | None:
    state = storage.get_json(RETRAINING_STATE_KEY)
    return datetime.fromisoformat(state["last_trained_at"]) if state else None


@app.get("/monitoring", summary="Dérive des données, santé du modèle et alertes")
def monitoring(
    storage: Storage,
    days: Annotated[int, Query(ge=1, le=90, description="Fenêtre d'analyse.")] = 7,
    html: Annotated[bool, Query(description="Inclure le rapport Evidently.")] = True,
) -> dict:
    since = now() - timedelta(days=days)
    # Les prédictions sont rangées par jour : on ne lit que les dossiers de la fenêtre.
    prediction_keys = [
        key
        for offset in range(days + 1)
        for key in storage.list_keys(
            f"predictions/{since + timedelta(days=offset):%Y-%m-%d}/"
        )
    ]
    feedbacks = [r for r in map(storage.get_json, storage.list_keys("feedback/")) if r]
    result = build_monitoring(
        get_reference(),
        read_since(storage, prediction_keys, since),
        [r for r in feedbacks if datetime.fromisoformat(r["timestamp"]) >= since],
        new_image_count(feedbacks, last_trained_at(storage)),
    )
    if not html:
        result["report_html"] = None
    return result
