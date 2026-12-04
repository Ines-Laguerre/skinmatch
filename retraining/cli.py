"""Étapes du réentraînement, appelées une à une par le DAG Airflow `retrain_oily`.

Code de sortie 99 : Airflow marque la tâche « skipped » (et les suivantes avec elle).
"""

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import requests
from huggingface_hub import HfApi
from mlflow import MlflowClient

from retraining import hub, registry, s3_data

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "oily"))  # oily/ n'est pas un paquet.
from tracking import setup_mlflow

logger = logging.getLogger(__name__)

SKIP = 99
LOGGER_URL = os.getenv("LOGGER_URL", "https://ineslgr-glowup-logger.hf.space")
MONITORING_DAYS = 90  # Durée de conservation des photos.


def should_retrain(monitoring: dict, force: bool) -> bool:
    for alert in monitoring["alerts"]:
        logger.warning("Alerte du monitoring : %s", alert["message"])
    if force:
        logger.info("Lancement forcé.")
        return True
    logger.info(
        "%d nouvelle(s) photo(s) labellisée(s), prêt : %s",
        monitoring["labeled_images"],
        monitoring["retraining_ready"],
    )
    return monitoring["retraining_ready"]


def check(args: argparse.Namespace) -> int:
    response = requests.get(
        f"{LOGGER_URL}/monitoring",
        params={"days": MONITORING_DAYS, "html": False},
        timeout=120,
    )
    response.raise_for_status()
    return 0 if should_retrain(response.json(), args.force) else SKIP


def download(args: argparse.Namespace) -> int:
    count = s3_data.download_images(
        s3_data.s3_client(), s3_data.bucket_name(), args.workdir / "images"
    )
    logger.info("%d photo(s) téléchargée(s) dans %s", count, args.workdir / "images")
    return 0


def compare(args: argparse.Namespace) -> int:
    setup_mlflow()
    client = MlflowClient()
    version, challenger_f1 = registry.version_f1(client, "challenger")
    _, champion_f1 = registry.version_f1(client, "champion")
    decision = {
        **registry.decide(challenger_f1, champion_f1, args.force),
        "version": version,
    }
    registry.record_decision(client, version, decision)
    (args.workdir / "decision.json").write_text(json.dumps(decision))
    logger.info("Challenger v%s : %s", version, decision)
    return 0


def publish(args: argparse.Namespace) -> int:
    decision = json.loads((args.workdir / "decision.json").read_text())
    if not decision["publish"]:
        logger.info("Rien à publier : %s", decision["reason"])
        return SKIP
    api = HfApi()
    tag = hub.next_tag(hub.existing_tags(api))
    hub.publish(api, args.workdir / "challenger.pt", tag)
    setup_mlflow()
    MlflowClient().set_model_version_tag(
        registry.MODEL_NAME, decision["version"], registry.HUB_TAG, tag
    )
    logger.info(
        "Challenger publié sur le Hub en %s. Mise en production : "
        "uv run --env-file .env python scripts/promote_model.py --tag %s",
        tag,
        tag,
    )
    return 0


def mark_done(args: argparse.Namespace) -> int:
    s3_data.write_state(s3_data.s3_client(), s3_data.bucket_name(), datetime.now(UTC))
    return 0


STEPS = {
    "check": check,
    "download": download,
    "compare": compare,
    "publish": publish,
    "mark-done": mark_done,
}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/glowup-retrain"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    sys.exit(STEPS[args.step](args))


if __name__ == "__main__":
    main()
