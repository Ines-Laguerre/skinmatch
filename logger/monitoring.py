"""Monitoring du modèle de type de peau : dérive des données (Evidently), santé du modèle, alertes."""

from datetime import datetime
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

REFERENCE_PATH = Path(__file__).resolve().parent / "reference.csv"
STAT_COLUMNS = ["brightness", "contrast", "sharpness", "mean_r", "mean_g", "mean_b"]
DRIFT_COLUMNS = [*STAT_COLUMNS, "prediction"]

# Seuils d'alerte (valeurs de démonstration, à ajuster avec plus de trafic).
MIN_PREDICTIONS = 5  # En dessous, un test de dérive n'a pas de sens.
DRIFT_SHARE_THRESHOLD = 0.5  # Part des colonnes en dérive.
MIN_CONFIDENCE = 0.6  # Référence : 0,97.
MIN_FACE_DETECTED_RATE = 0.8  # Référence : 0,93.
MIN_FEEDBACK_ACCURACY = 0.7
MIN_FEEDBACKS = 5
RETRAIN_MIN_IMAGES = 5


def load_reference() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_PATH)


def predictions_frame(records: list[dict]) -> pd.DataFrame:
    """Logs de prédiction (JSON) → une ligne par prédiction, stats d'image à plat."""
    rows = [
        {
            **{name: (r.get("image_stats") or {}).get(name) for name in STAT_COLUMNS},
            "prediction": r["prediction"],
            "confidence": r["confidence"],
            "face_detected": r.get("face_detected"),
        }
        for r in records
    ]
    return pd.DataFrame(rows, columns=[*DRIFT_COLUMNS, "confidence", "face_detected"])


def feedback_accuracy(records: list[dict]) -> float | None:
    """Part des prédictions jugées correctes par les utilisateurs ; None sans feedback."""
    if not records:
        return None
    return sum(bool(r["skin_type_correct"]) for r in records) / len(records)


def new_image_count(feedbacks: list[dict], since: datetime | None) -> int:
    """Photos labellisées reçues après le dernier réentraînement (toutes s'il n'y en a pas eu)."""
    return sum(
        1
        for r in feedbacks
        if r.get("image_key")
        and (since is None or datetime.fromisoformat(r["timestamp"]) > since)
    )


def is_drifted(method: str, value: float, threshold: float) -> bool:
    # p-value : dérive si elle est petite ; distance : dérive si elle est grande.
    return value < threshold if "p_value" in method else value >= threshold


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[list[str], str]:
    """Colonnes en dérive selon Evidently, et rapport HTML."""
    definition = DataDefinition(
        numerical_columns=STAT_COLUMNS, categorical_columns=["prediction"]
    )
    snapshot = Report([DataDriftPreset(columns=DRIFT_COLUMNS)]).run(
        Dataset.from_pandas(current[DRIFT_COLUMNS], data_definition=definition),
        Dataset.from_pandas(reference[DRIFT_COLUMNS], data_definition=definition),
    )
    drifted = [
        metric["config"]["column"]
        for metric in snapshot.dict()["metrics"]
        if metric["config"].get("column")
        and is_drifted(
            metric["config"]["method"],
            float(metric["value"]),
            metric["config"]["threshold"],
        )
    ]
    return drifted, snapshot.get_html_str(as_iframe=False)


def alert(name: str, value: float, threshold: float, message: str) -> dict:
    return {
        "name": name,
        "value": round(value, 3),
        "threshold": threshold,
        "message": message,
    }


def compute_alerts(
    current: pd.DataFrame, drifted: list[str], accuracy: float | None, n_feedbacks: int
) -> list[dict]:
    alerts = []
    drift_share = len(drifted) / len(DRIFT_COLUMNS)
    if drift_share >= DRIFT_SHARE_THRESHOLD:
        alerts.append(
            alert(
                "data_drift",
                drift_share,
                DRIFT_SHARE_THRESHOLD,
                f"Dérive des données : {', '.join(drifted)}.",
            )
        )
    confidence = float(current["confidence"].mean())
    if confidence < MIN_CONFIDENCE:
        alerts.append(
            alert(
                "low_confidence",
                confidence,
                MIN_CONFIDENCE,
                "Confiance moyenne du modèle trop basse.",
            )
        )
    face_rate = float(current["face_detected"].fillna(False).astype(bool).mean())
    if face_rate < MIN_FACE_DETECTED_RATE:
        alerts.append(
            alert(
                "face_not_detected",
                face_rate,
                MIN_FACE_DETECTED_RATE,
                "Trop de photos sans visage détecté (cadrage, qualité).",
            )
        )
    if (
        accuracy is not None
        and n_feedbacks >= MIN_FEEDBACKS
        and accuracy < MIN_FEEDBACK_ACCURACY
    ):
        alerts.append(
            alert(
                "low_feedback_accuracy",
                accuracy,
                MIN_FEEDBACK_ACCURACY,
                "Les utilisateurs signalent trop d'erreurs de type de peau.",
            )
        )
    return alerts


def build_monitoring(
    reference: pd.DataFrame,
    prediction_records: list[dict],
    feedback_records: list[dict],
    image_count: int,
) -> dict:
    """Résultat complet renvoyé par GET /monitoring (et lu par Airflow)."""
    current = predictions_frame(prediction_records)
    accuracy = feedback_accuracy(feedback_records)
    result = {
        "n_predictions": len(current),
        "n_feedbacks": len(feedback_records),
        "feedback_accuracy": accuracy,
        "labeled_images": image_count,
        "retraining_ready": image_count >= RETRAIN_MIN_IMAGES,
        "enough_data": len(current) >= MIN_PREDICTIONS,
        "metrics": {},
        "drifted_columns": [],
        "alerts": [],
        "report_html": None,
    }
    if not result["enough_data"]:
        return result
    drifted, html = drift_report(reference, current)
    result.update(
        metrics={
            "mean_confidence": round(float(current["confidence"].mean()), 3),
            "face_detected_rate": round(
                float(current["face_detected"].fillna(False).astype(bool).mean()), 3
            ),
            "prediction_distribution": current["prediction"]
            .value_counts(normalize=True)
            .round(3)
            .to_dict(),
        },
        drifted_columns=drifted,
        alerts=compute_alerts(current, drifted, accuracy, len(feedback_records)),
        report_html=html,
    )
    return result
