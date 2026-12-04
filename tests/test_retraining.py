from pathlib import Path
from types import SimpleNamespace

import pytest

from retraining import hub, registry, s3_data
from retraining.cli import should_retrain
from retraining.promote import promote


@pytest.mark.parametrize(
    ("existing", "expected"),
    [([], "v1"), (["v1"], "v2"), (["v1", "v10", "latest"], "v11")],
)
def test_next_tag(existing, expected):
    assert hub.next_tag(existing) == expected


def test_publish_tags_the_uploaded_commit():
    calls = {}

    class FakeApi:
        def upload_file(self, **kwargs):
            calls["path"] = kwargs["path_in_repo"]
            return SimpleNamespace(oid="abc123")

        def create_tag(self, repo_id, tag, revision):
            calls["tag"] = (tag, revision)

    hub.publish(FakeApi(), Path("challenger.pt"), "v2")
    assert calls == {"path": hub.WEIGHTS_PATH, "tag": ("v2", "abc123")}


def test_decide_publishes_only_a_better_challenger():
    assert registry.decide(0.97, 0.95, force=False)["publish"] is True
    assert registry.decide(0.95, 0.95, force=False)["publish"] is False
    forced = registry.decide(0.90, 0.95, force=True)
    assert forced["publish"] is True and "forcée" in forced["reason"]


def test_version_for_hub_tag():
    versions = [
        SimpleNamespace(version="4", tags={}),
        SimpleNamespace(version="5", tags={registry.HUB_TAG: "v2"}),
    ]
    client = SimpleNamespace(search_model_versions=lambda query: versions)
    assert registry.version_for_hub_tag(client, "v2") == "5"
    with pytest.raises(LookupError):
        registry.version_for_hub_tag(client, "v9")


@pytest.mark.parametrize(
    ("ready", "force", "expected"),
    [(True, False, True), (False, False, False), (False, True, True)],
)
def test_should_retrain(ready, force, expected):
    monitoring = {
        "alerts": [],
        "labeled_images": 5 if ready else 2,
        "retraining_ready": ready,
    }
    assert should_retrain(monitoring, force) is expected


def test_download_images_keeps_label_folders(tmp_path):
    keys = ["images/dry/a.jpg", "images/oily/b.png"]

    class FakeClient:
        def get_paginator(self, name):
            return SimpleNamespace(
                paginate=lambda **kw: [{"Contents": [{"Key": k} for k in keys]}]
            )

        def download_file(self, bucket, key, target):
            Path(target).write_bytes(b"img")

    assert s3_data.download_images(FakeClient(), "bucket", tmp_path) == 2
    assert (tmp_path / "dry" / "a.jpg").exists()
    assert (tmp_path / "oily" / "b.png").exists()


class FakeHubApi:
    def __init__(self):
        self.served = None

    def list_repo_refs(self, repo_id):
        return SimpleNamespace(
            tags=[SimpleNamespace(name="v1"), SimpleNamespace(name="v2")]
        )

    def add_space_variable(self, space, key, value):
        self.served = value


class FakeMlflow:
    def __init__(self, versions):
        self.versions, self.champion = versions, None

    def search_model_versions(self, query):
        return self.versions

    def set_registered_model_alias(self, name, alias, version):
        self.champion = version


def test_promote_serves_tag_and_moves_champion():
    api = FakeHubApi()
    client = FakeMlflow([SimpleNamespace(version="4", tags={registry.HUB_TAG: "v2"})])
    promote(api, client, "v2")
    assert api.served == "v2" and client.champion == "4"


def test_promote_without_mlflow_version_keeps_champion():
    api, client = FakeHubApi(), FakeMlflow([])
    promote(api, client, "v1")
    assert api.served == "v1" and client.champion is None


def test_promote_rejects_unknown_tag():
    api = FakeHubApi()
    with pytest.raises(ValueError):
        promote(api, FakeMlflow([]), "v9")
    assert api.served is None
