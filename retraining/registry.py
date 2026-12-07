"""Registre MLflow : comparaison du challenger au champion sur le jeu de test fixe."""

from mlflow import MlflowClient

MODEL_NAME = "oily-skin-type"
METRIC = "test_f1_weighted"
HUB_TAG = "hub_tag"


def version_f1(client: MlflowClient, alias: str) -> tuple[str, float]:
    """Version portant l'alias, et son F1 sur le jeu de test fixe."""
    version = client.get_model_version_by_alias(MODEL_NAME, alias)
    metrics = client.get_run(version.run_id).data.metrics
    return version.version, metrics[METRIC]


def decide(challenger_f1: float, champion_f1: float, force: bool) -> dict:
    """Publier seulement si le challenger est strictement meilleur, sauf lancement forcé."""
    better = challenger_f1 > champion_f1
    if better:
        reason = "challenger meilleur que le champion"
    elif force:
        reason = "publication forcée (lancement manuel)"
    else:
        reason = "challenger pas meilleur : rien n'est publié"
    return {
        "publish": better or force,
        "reason": reason,
        "challenger_f1": challenger_f1,
        "champion_f1": champion_f1,
    }


def record_decision(client: MlflowClient, version: str, decision: dict) -> None:
    """Trace la comparaison sur la version du challenger, consultable dans l'UI MLflow."""
    client.set_model_version_tag(MODEL_NAME, version, "comparison", decision["reason"])
    client.set_model_version_tag(
        MODEL_NAME, version, "champion_f1", str(round(decision["champion_f1"], 4))
    )


def version_for_hub_tag(client: MlflowClient, tag: str) -> str:
    """Version MLflow publiée sur le Hub sous cette étiquette (vN)."""
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if version.tags.get(HUB_TAG) == tag:
            return version.version
    raise LookupError(f"Aucune version MLflow publiée avec l'étiquette {tag}.")
