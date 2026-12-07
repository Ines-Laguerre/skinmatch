"""Réentraînement du modèle oily : chaque jour si assez de nouvelles photos, ou à la main (force).

Le DAG ne contient pas de logique : chaque tâche lance une commande du projet (retraining/cli.py,
oily/train.py) dans l'environnement uv du dépôt. Une sortie 99 marque la tâche « skipped ».
"""

import os
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

REPO_ROOT = os.environ["GLOWUP_REPO_ROOT"]  # Défini par airflow/start.sh.
WORKDIR = "/tmp/glowup-retrain/{{ run_id | replace(':', '') | replace('+', '') }}"
FORCE = "{% if params.force %} --force{% endif %}"
RUN = "uv run --env-file .env python"


def step(name: str, **kwargs) -> BashOperator:
    return BashOperator(
        task_id=name.replace("-", "_"),
        bash_command=f"{RUN} -m retraining.cli {name} --workdir {WORKDIR}{FORCE}",
        cwd=REPO_ROOT,
        **kwargs,
    )


with DAG(
    dag_id="retrain_oily",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    params={
        "force": Param(
            False,
            type="boolean",
            description="Entraîner sous le seuil et publier même si le challenger n'est pas meilleur.",
        )
    },
):
    train = BashOperator(
        task_id="train",
        bash_command=(
            f"{RUN} oily/train.py --extra-data-dir {WORKDIR}/images"
            f" --output {WORKDIR}/challenger.pt --unfreeze-blocks 2"
        ),
        cwd=REPO_ROOT,
    )
    compare = step("compare")
    publish = step("publish")
    # Pas après un check sauté (rien n'a été entraîné), mais après un publish sauté
    # (les photos ont servi, elles ne doivent pas relancer un entraînement demain).
    mark_done = step("mark-done", trigger_rule="none_failed_min_one_success")

    step("check") >> step("download") >> train >> compare >> publish
    [compare, publish] >> mark_done
