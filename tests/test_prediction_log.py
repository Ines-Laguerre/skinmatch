import json

import prediction_log
from PIL import Image
from prediction_log import build_prediction_log, send_prediction_log

RESULT = {"class": "oily", "confidence": 0.8, "face_detected": True}
IMAGE = Image.new("RGB", (32, 24), (120, 90, 80))


def test_log_contains_prediction_and_input_stats():
    log = build_prediction_log(RESULT, IMAGE)
    assert log["prediction"] == "oily"
    assert log["face_detected"] is True
    assert (log["image_stats"]["width"], log["image_stats"]["height"]) == (32, 24)


def test_nothing_is_sent_without_logger_url(monkeypatch):
    monkeypatch.setattr(prediction_log, "LOGGER_URL", None)

    def fail(*args, **kwargs):
        raise AssertionError("aucun envoi attendu")

    monkeypatch.setattr(prediction_log.urllib.request, "urlopen", fail)
    send_prediction_log(RESULT, IMAGE)


def test_log_is_posted_to_prediction_route(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["url"], sent["body"] = request.full_url, json.loads(request.data)
        return type("Response", (), {"close": lambda self: None})()

    monkeypatch.setattr(prediction_log, "LOGGER_URL", "http://logger:8000")
    monkeypatch.setattr(prediction_log.urllib.request, "urlopen", fake_urlopen)
    send_prediction_log(RESULT, IMAGE)
    assert sent["url"] == "http://logger:8000/prediction"
    assert sent["body"]["confidence"] == 0.8


def test_logger_down_never_raises(monkeypatch):
    def down(*args, **kwargs):
        raise OSError("connexion refusée")

    monkeypatch.setattr(prediction_log, "LOGGER_URL", "http://logger:8000")
    monkeypatch.setattr(prediction_log.urllib.request, "urlopen", down)
    send_prediction_log(RESULT, IMAGE)
