"""Met en production une version publiée sur le Hub (vN) : promotion ou rollback.

Usage : uv run --env-file .env python -m retraining.promote --tag v2
"""

import argparse
import logging

from huggingface_hub import HfApi
from mlflow import MlflowClient

from retraining import hub, registry
from retraining.cli import setup_mlflow

logger = logging.getLogger(__name__)


def promote(api: HfApi, client: MlflowClient, tag: str) -> None:
    """Fait servir vN par l'API oily et déplace l'alias MLflow champion."""
    if tag not in hub.existing_tags(api):
        raise ValueError(f"Étiquette {tag} absente de {hub.REPO_ID}.")
    hub.serve_revision(api, tag)
    logger.info(
        "Le Space %s sert maintenant %s (redémarrage en cours).", hub.OILY_SPACE, tag
    )
    try:
        version = registry.version_for_hub_tag(client, tag)
    except LookupError:
        logger.warning("%s n'a pas de version MLflow : alias champion inchangé.", tag)
        return
    client.set_registered_model_alias(registry.MODEL_NAME, "champion", version)
    logger.info("Alias champion sur la version MLflow %s.", version)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="Étiquette du Hub, par exemple v2")
    args = parser.parse_args()
    setup_mlflow()
    promote(HfApi(), MlflowClient(), args.tag)


if __name__ == "__main__":
    main()
