"""Déploie chaque service sur son Space Hugging Face (Docker) ; lancé à la main ou par le CD."""

import argparse
import logging
import subprocess
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OWNER = "InesLgr"
# Dossier du service -> (nom du Space, port exposé par son Dockerfile).
SERVICES = {
    "logger": ("glowup-logger", 8000),
    "acne": ("glowup-acne", 8000),
    "oily": ("glowup-oily", 8000),
    "product": ("glowup-product", 8000),
    "streamlit": ("glowup-app", 8501),
}
# Variables d'environnement de chaque Space : nom -> (service appelé, route).
SPACE_VARIABLES = {
    "streamlit": {
        "ACNE_API_URL": ("acne", "/predict"),
        "OILY_API_URL": ("oily", "/predict"),
        "PRODUCT_API_URL": ("product", "/recommend"),
        "LOGGER_URL": ("logger", ""),
    },
    "oily": {"LOGGER_URL": ("logger", "")},
}


def space_url(owner: str, service: str) -> str:
    """URL publique d'un Space : https://<owner>-<nom>.hf.space, en minuscules."""
    return f"https://{owner.lower()}-{SERVICES[service][0]}.hf.space"


def space_readme(service: str, port: int) -> bytes:
    """En-tête de configuration exigé par un Space Docker."""
    return (
        f"---\ntitle: GlowUp AI {service}\nsdk: docker\napp_port: {port}\npinned: false\n---\n\n"
        f"Service `{service}` de GlowUp AI, déployé depuis le dépôt GitHub (dossier `{service}/`).\n"
    ).encode()


def tracked_files(service: str) -> list[str]:
    """Fichiers versionnés du service : jamais de poids, de secrets ni de cache."""
    output = subprocess.run(
        ["git", "ls-files", service],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return output.splitlines()


def current_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def deploy(api: HfApi, owner: str, service: str, commit: str) -> None:
    space_name, port = SERVICES[service]
    repo_id = f"{owner}/{space_name}"
    api.create_repo(
        repo_id, repo_type="space", space_sdk="docker", private=False, exist_ok=True
    )
    operations = [
        CommitOperationAdd(
            path_in_repo=path.removeprefix(f"{service}/"),
            path_or_fileobj=str(REPO_ROOT / path),
        )
        for path in tracked_files(service)
    ]
    operations.append(
        CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=space_readme(service, port)
        )
    )
    api.create_commit(
        repo_id, operations, commit_message=f"Deploy {commit}", repo_type="space"
    )
    for name, (target, route) in SPACE_VARIABLES.get(service, {}).items():
        api.add_space_variable(repo_id, name, space_url(owner, target) + route)
    logger.info("%s déployé : %s", repo_id, space_url(owner, service))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--owner",
        default=DEFAULT_OWNER,
        help="Compte Hugging Face propriétaire des Spaces.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    api = HfApi()  # Jeton lu dans HF_TOKEN.
    commit = current_commit()
    for service in SERVICES:
        deploy(api, args.owner, service, commit)


if __name__ == "__main__":
    main()
