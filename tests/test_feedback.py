import feedback
import requests
from feedback import build_feedback, send_feedback

ANALYSIS = {
    "oily": {"prediction": "oily", "confidence": 0.9},
    "acne": {"prediction": "acne"},
    "recommendation": {"product_name": "Gel nettoyant"},
}


def test_correct_prediction_keeps_predicted_label():
    payload = build_feedback(ANALYSIS, True, "dry", True, True, False)
    assert payload["skin_type_label"] == "oily"


def test_wrong_prediction_records_corrected_label():
    payload = build_feedback(ANALYSIS, False, "dry", None, None, False)
    assert payload["skin_type_correct"] is False
    assert payload["skin_type_label"] == "dry"


def test_send_feedback_anonymizes_filename(monkeypatch):
    sent = {}

    def fake_post(url, data, files, timeout):
        sent["files"] = files
        return type("Response", (), {"raise_for_status": lambda self: None})()

    monkeypatch.setattr(feedback.requests, "post", fake_post)
    assert send_feedback({}, ("prenom_nom_selfie.JPG", b"x", "image/jpeg"))
    assert sent["files"]["image"][0] == "image.jpg"


def test_send_feedback_never_raises_when_logger_is_down(monkeypatch):
    def failing_post(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(feedback.requests, "post", failing_post)
    assert send_feedback({}, None) is False
