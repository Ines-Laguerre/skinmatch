"""Envoi des prédictions au logger, pour le monitoring ; ne fait jamais échouer l'inférence."""

import json
import logging
import os
import urllib.request

from image_stats import compute_image_stats
from PIL import Image

logger = logging.getLogger(__name__)

LOGGER_URL = os.getenv("LOGGER_URL")
# Envoi en tâche de fond, après la réponse : un délai large ne ralentit pas l'utilisateur
# et couvre le premier appel au logger (~4 s, connexion S3 à établir).
TIMEOUT_SECONDS = 10


def build_prediction_log(result: dict, image: Image.Image) -> dict:
    """Statistiques calculées sur la photo reçue : c'est la distribution d'entrée qu'on surveille."""
    return {
        "model": "oily",
        "prediction": result["class"],
        "confidence": result["confidence"],
        "face_detected": result["face_detected"],
        "image_stats": compute_image_stats(image),
    }


def send_prediction_log(result: dict, image: Image.Image) -> None:
    if not LOGGER_URL:
        return
    try:
        request = urllib.request.Request(
            f"{LOGGER_URL}/prediction",
            data=json.dumps(build_prediction_log(result, image)).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS).close()
    except Exception as exc:  # noqa: BLE001 - le monitoring ne doit jamais casser l'API.
        logger.warning("Prédiction non transmise au logger : %s", exc)
