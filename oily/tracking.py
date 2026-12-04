"""Suivi MLflow de l'entraînement : configuration, paramètres, métriques, modèle."""

import os
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from mobilenetv2 import CLASS_NAMES
from sklearn.metrics import confusion_matrix
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "oily-skin-type"
REGISTERED_MODEL_NAME = "oily-skin-type"


def setup_mlflow() -> None:
    """Suivi local (sqlite + mlruns/) par défaut ; `MLFLOW_TRACKING_URI` pour un serveur."""
    remote_uri = os.getenv("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(remote_uri or f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        artifact_location = None if remote_uri else (REPO_ROOT / "mlruns").as_uri()
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_location)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_evaluation(
    best_val_f1: float, test_metrics: dict[str, float], y_true: list, y_pred: list
) -> None:
    mlflow.log_metric("best_val_f1", best_val_f1)
    mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    mlflow.log_dict(
        {"labels": CLASS_NAMES, "rows_true_cols_pred": matrix.tolist()},
        "test_confusion_matrix.json",
    )


def log_model(model: nn.Module, checkpoint: Path) -> str:
    """Logge le checkpoint, enregistre le modèle avec l'alias `challenger` ; renvoie la version.

    La promotion en `champion` reste une décision humaine.
    """
    mlflow.log_artifact(str(checkpoint), artifact_path="checkpoint")
    # Exigé par le format pt2 de MLflow 3 ; sert aussi à inférer la signature d'entrée.
    input_example = torch.zeros(1, 3, 224, 224).numpy()
    info = mlflow.pytorch.log_model(
        model.cpu(),
        name="model",
        registered_model_name=REGISTERED_MODEL_NAME,
        input_example=input_example,
    )
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(
        REGISTERED_MODEL_NAME, "challenger", version
    )
    return version
