import feedback
import requests
from feedback import build_feedback, delete_feedback, send_feedback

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


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.body = body or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self.body


def test_send_feedback_returns_reference_and_anonymizes_filename(monkeypatch):
    sent = {}

    def fake_post(url, data, files, timeout):
        sent["url"], sent["files"] = url, files
        return FakeResponse(body={"id": "abc"})

    monkeypatch.setattr(feedback.requests, "post", fake_post)
    image = ("prenom_nom_selfie.JPG", b"x", "image/jpeg")
    assert send_feedback({}, image) == "abc"
    assert sent["url"].endswith("/feedback")
    assert sent["files"]["image"][0] == "image.jpg"


def test_send_feedback_never_raises_when_logger_is_down(monkeypatch):
    def failing_post(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(feedback.requests, "post", failing_post)
    assert send_feedback({}, None) is None


def test_delete_feedback_reports_success_and_unknown_reference(monkeypatch):
    status = {"code": 200}
    monkeypatch.setattr(
        feedback.requests,
        "delete",
        lambda url, timeout: FakeResponse(status_code=status["code"]),
    )
    assert delete_feedback(" abc ") is True
    status["code"] = 404
    assert delete_feedback("abc") is False
