from datetime import UTC, datetime

import pytest
from monitoring import (
    RETRAIN_MIN_IMAGES,
    STAT_COLUMNS,
    build_monitoring,
    feedback_accuracy,
    is_drifted,
    load_reference,
    new_image_count,
)


@pytest.fixture(scope="module")
def reference():
    return load_reference()


def records_from(frame, **changes):
    """Logs de prédiction au format du logger, construits depuis des lignes de référence."""
    return [
        {
            "prediction": row["prediction"],
            "confidence": row["confidence"],
            "face_detected": bool(row["face_detected"]),
            "image_stats": {name: row[name] for name in STAT_COLUMNS},
            **changes,
        }
        for _, row in frame.iterrows()
    ]


def names(result):
    return {a["name"] for a in result["alerts"]}


def test_not_enough_data_gives_no_report(reference):
    result = build_monitoring(reference, records_from(reference.head(3)), [], 0)
    assert result["enough_data"] is False
    assert result["alerts"] == [] and result["report_html"] is None


def test_data_like_reference_raises_no_alert(reference):
    current = reference.sample(60, random_state=0)
    result = build_monitoring(reference, records_from(current), [], 0)
    assert result["alerts"] == []
    assert "<html" in result["report_html"].lower()


def test_darker_sharper_photos_raise_data_drift(reference):
    current = reference.sample(30, random_state=0).copy()
    current["brightness"] *= 0.5
    current[["mean_r", "mean_g", "mean_b"]] *= 0.5
    current["sharpness"] *= 4
    result = build_monitoring(reference, records_from(current), [], 0)
    assert "data_drift" in names(result)
    assert "brightness" in result["drifted_columns"]


def test_low_confidence_and_missing_faces_raise_alerts(reference):
    current = reference.sample(30, random_state=0)
    records = records_from(current, confidence=0.4, face_detected=False)
    result = build_monitoring(reference, records, [], 0)
    assert {"low_confidence", "face_not_detected"} <= names(result)


def test_feedback_accuracy_alert_needs_enough_feedbacks(reference):
    current = records_from(reference.sample(30, random_state=0))
    wrong = [{"skin_type_correct": False}]
    assert "low_feedback_accuracy" not in names(
        build_monitoring(reference, current, wrong * 4, 0)
    )
    assert "low_feedback_accuracy" in names(
        build_monitoring(reference, current, wrong * 5, 0)
    )


def test_retraining_ready_from_threshold(reference):
    records = records_from(reference.head(3))
    assert not build_monitoring(reference, records, [], RETRAIN_MIN_IMAGES - 1)[
        "retraining_ready"
    ]
    assert build_monitoring(reference, records, [], RETRAIN_MIN_IMAGES)[
        "retraining_ready"
    ]


def test_feedback_accuracy_and_drift_direction():
    assert feedback_accuracy([]) is None
    assert (
        feedback_accuracy([{"skin_type_correct": True}, {"skin_type_correct": False}])
        == 0.5
    )
    assert is_drifted("K-S p_value", 0.01, 0.05)
    assert not is_drifted("K-S p_value", 0.5, 0.05)
    assert is_drifted("Wasserstein distance (normed)", 0.2, 0.1)


def test_new_image_count_keeps_photos_after_last_training():
    feedbacks = [
        {"image_key": "images/dry/a.jpg", "timestamp": "2026-12-01T10:00:00+00:00"},
        {"image_key": "images/oily/b.png", "timestamp": "2026-12-03T10:00:00+00:00"},
        {"timestamp": "2026-12-03T11:00:00+00:00"},
    ]
    assert new_image_count(feedbacks, None) == 2
    assert new_image_count(feedbacks, datetime(2026, 12, 2, tzinfo=UTC)) == 1
