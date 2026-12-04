"""Publication des poids sur le dépôt de modèles Hugging Face, une étiquette par version (v1, v2…)."""

import re
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "InesLgr/glowup-models"
# Chemin lu par l'API oily (oily/app.py) ; la version servie est choisie par l'étiquette.
WEIGHTS_PATH = "oily/mobilenetv2_generated_dataset_oily_dry_normal_v1.pt"
OILY_SPACE = "InesLgr/glowup-oily"


def next_tag(existing: list[str]) -> str:
    numbers = [int(m.group(1)) for t in existing if (m := re.fullmatch(r"v(\d+)", t))]
    return f"v{max(numbers, default=0) + 1}"


def existing_tags(api: HfApi) -> list[str]:
    return [tag.name for tag in api.list_repo_refs(REPO_ID).tags]


def publish(api: HfApi, checkpoint: Path, tag: str) -> None:
    """Envoie les poids puis étiquette ce commit : la production n'en change pas tant que
    MODEL_REVISION ne pointe pas dessus."""
    commit = api.upload_file(
        path_or_fileobj=str(checkpoint),
        path_in_repo=WEIGHTS_PATH,
        repo_id=REPO_ID,
        commit_message=f"Challenger {tag}",
    )
    api.create_tag(REPO_ID, tag=tag, revision=commit.oid)


def serve_revision(api: HfApi, tag: str) -> None:
    """Fait servir cette version par l'API oily (le Space redémarre)."""
    api.add_space_variable(OILY_SPACE, "MODEL_REVISION", tag)
