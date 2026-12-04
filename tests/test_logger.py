import json
from uuid import uuid4

import pytest
from api import app, get_storage
from fastapi.testclient import TestClient


class FakeStorage:
    """Remplace S3 : aucun appel réseau dans les tests."""

    def __init__(self) -> None:
        self.objects: dict[str, object] = {}

    def put_json(self, key: str, data: dict) -> None:
        self.objects[key] = data

    def put_bytes(self, key: str, content: bytes, content_type: str) -> None:
        self.objects[key] = content

    def get_json(self, key: str) -> dict | None:
        return self.objects.get(key)

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)


FEEDBACK = {
    "skin_type_predicted": "oily",
    "skin_type_confidence": 0.9,
    "skin_type_correct": False,
    "skin_type_label": "dry",
    "acne_predicted": "normal",
    "acne_correct": True,
    "product_name": "Gel",
    "product_useful": True,
    "image_consent": True,
}
IMAGE = {"image": ("image.jpg", b"fake-jpeg", "image/jpeg")}


@pytest.fixture
def storage():
    fake = FakeStorage()
    app.dependency_overrides[get_storage] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def client(storage):
    return TestClient(app)


def post_feedback(client, files=None, **changes):
    payload = json.dumps({**FEEDBACK, **changes})
    return client.post("/feedback", data={"payload": payload}, files=files)


def test_prediction_is_stored(client, storage):
    response = client.post(
        "/prediction",
        json={"model": "oily", "prediction": "oily", "confidence": 0.8},
    )
    assert response.status_code == 200
    (key,) = storage.objects
    assert key.startswith("predictions/") and key.endswith(
        f"{response.json()['id']}.json"
    )


def test_feedback_without_image_is_stored(client, storage):
    response = post_feedback(client)
    assert response.status_code == 200
    record = storage.objects[f"feedback/{response.json()['id']}.json"]
    assert record["skin_type_label"] == "dry"
    assert record["image_key"] is None


def test_image_with_consent_is_stored_under_label(client, storage):
    response = post_feedback(client, files=IMAGE)
    log_id = response.json()["id"]
    assert storage.objects[f"images/dry/{log_id}.jpg"] == b"fake-jpeg"


def test_image_without_consent_is_refused(client, storage):
    response = post_feedback(client, files=IMAGE, image_consent=False)
    assert response.status_code == 400
    assert storage.objects == {}


def test_invalid_label_is_refused(client, storage):
    response = post_feedback(client, skin_type_label="greasy")
    assert response.status_code == 400
    assert storage.objects == {}


def test_unsupported_image_format_is_refused(client, storage):
    files = {"image": ("image.gif", b"gif", "image/gif")}
    assert post_feedback(client, files=files).status_code == 400
    assert storage.objects == {}


def test_delete_removes_feedback_and_image(client, storage):
    log_id = post_feedback(client, files=IMAGE).json()["id"]
    assert client.delete(f"/feedback/{log_id}").status_code == 200
    assert storage.objects == {}


def test_delete_unknown_feedback_returns_404(client):
    assert client.delete(f"/feedback/{uuid4()}").status_code == 404


def test_delete_rejects_non_uuid_id(client):
    assert client.delete("/feedback/not-a-uuid").status_code == 422
