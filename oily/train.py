"""Entraînement du modèle de type de peau (dry / normal / oily)."""

import argparse
import copy
import logging
import time
from pathlib import Path

import mlflow
import torch
from dataset import (
    DEFAULT_DATA_DIR,
    add_extra_samples,
    describe_splits,
    list_samples,
    make_loaders,
    preprocess_splits,
    split_samples,
)
from mobilenetv2 import CLASS_NAMES, build_model
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from tracking import log_evaluation, log_model, setup_mlflow

logger = logging.getLogger(__name__)

# Nom distinct du modèle servi par l'API, pour ne jamais l'écraser par erreur.
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "models" / "mobilenetv2_oily_train_script.pt"
)
# Grille de tuning (--tune) : taux d'apprentissage x nombre de blocs du backbone dégelés.
TUNING_GRID = [(lr, blocks) for lr in (1e-3, 3e-4) for blocks in (0, 2)]


def set_seed(seed: int) -> None:
    """Graine torch : initialisation de la tête et augmentations torchvision."""
    torch.manual_seed(seed)


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_pretrained_model(unfreeze_blocks: int) -> nn.Module:
    """Architecture de l'API, backbone ImageNet gelé sauf ses `unfreeze_blocks` derniers blocs."""
    model = build_model(freeze_backbone=True)
    imagenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.features.load_state_dict(imagenet.features.state_dict())
    if unfreeze_blocks:
        for param in model.features[-unfreeze_blocks:].parameters():
            param.requires_grad = True
    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for inputs, labels in loader:
            y_pred.extend(model(inputs.to(device)).argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())
    return y_true, y_pred


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """Accuracy, F1 pondéré et macro, précision / rappel / F1 par classe."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    for i, name in enumerate(CLASS_NAMES):
        metrics[f"precision_{name}"] = precision[i]
        metrics[f"recall_{name}"] = recall[i]
        metrics[f"f1_{name}"] = f1[i]
    return {key: float(value) for key, value in metrics.items()}


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    epochs: int,
    lr: float,
    device: torch.device,
) -> float:
    """Entraîne la tête et recharge l'epoch au meilleur F1 de validation ; renvoie ce F1."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=lr
    )
    best_f1, best_state = -1.0, copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_f1 = compute_metrics(*predict_loader(model, loaders["val"], device))[
            "f1_weighted"
        ]
        logger.info(
            "Epoch %2d/%d | train loss %.4f | val F1 %.4f", epoch, epochs, loss, val_f1
        )
        mlflow.log_metrics({"train_loss": loss, "val_f1": val_f1}, step=epoch)
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_f1


def train_candidate(
    splits: dict,
    images: dict,
    lr: float,
    unfreeze_blocks: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, float]:
    """Entraîne un candidat dans un run MLflow imbriqué ; renvoie le modèle et son F1 de validation."""
    with mlflow.start_run(run_name=f"lr={lr} unfreeze={unfreeze_blocks}", nested=True):
        mlflow.log_params({"lr": lr, "unfreeze_blocks": unfreeze_blocks})
        set_seed(args.seed)
        loaders = make_loaders(splits, images, args.batch_size, args.seed)
        model = build_pretrained_model(unfreeze_blocks).to(device)
        best_val_f1 = fit(model, loaders, args.epochs, lr, device)
        mlflow.log_metric("best_val_f1", best_val_f1)
    return model, best_val_f1


def save_checkpoint(model: nn.Module, path: Path, metadata: dict) -> None:
    """Même format que le notebook : chargeable par `predict.load_model`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--extra-data-dir",
        type=Path,
        help="Images labellisées pour le réentraînement (<dossier>/<classe>/), ajoutées au train seulement.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--unfreeze-blocks", type=int, default=0)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Teste TUNING_GRID et garde le meilleur F1 de validation.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Affiche le split sans entraîner."
    )
    return parser.parse_args()


def main() -> None:
    # force=True : MLflow configure déjà le logging à l'import.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
    )
    args = parse_args()
    set_seed(args.seed)
    splits = split_samples(*list_samples(args.data_dir), args.seed)
    if args.extra_data_dir:
        splits = add_extra_samples(splits, args.extra_data_dir)
    describe_splits(splits)
    if args.dry_run:
        return

    grid = TUNING_GRID if args.tune else [(args.lr, args.unfreeze_blocks)]
    setup_mlflow()
    with mlflow.start_run():
        mlflow.log_params(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "tuning": args.tune,
                "data_dir": args.data_dir.name,
                "extra_data_dir": args.extra_data_dir.name
                if args.extra_data_dir
                else "none",
                **{f"{name}_size": len(paths) for name, (paths, _) in splits.items()},
            }
        )
        device = resolve_device()
        start = time.perf_counter()
        images = preprocess_splits(splits)
        candidates = [
            (*train_candidate(splits, images, lr, blocks, args, device), lr, blocks)
            for lr, blocks in grid
        ]
        model, best_val_f1, lr, blocks = max(candidates, key=lambda c: c[1])
        mlflow.log_params({"lr": lr, "unfreeze_blocks": blocks})
        # Le test n'est évalué qu'une fois, sur le candidat retenu par la validation.
        loaders = make_loaders(splits, images, args.batch_size, args.seed)
        y_true, y_pred = predict_loader(model, loaders["test"], device)
        test_metrics = compute_metrics(y_true, y_pred)
        logger.info(
            "Durée %.0f s sur %s | retenu lr=%s unfreeze=%s | val F1 %.4f | test %s",
            time.perf_counter() - start,
            device,
            lr,
            blocks,
            best_val_f1,
            {k: round(v, 3) for k, v in test_metrics.items()},
        )
        log_evaluation(best_val_f1, test_metrics, y_true, y_pred)
        save_checkpoint(
            model,
            args.output,
            {
                "architecture": "MobileNetV2",
                "num_classes": len(CLASS_NAMES),
                "class_names": CLASS_NAMES,
            },
        )
        version = log_model(model, args.output)
        logger.info(
            "Modèle sauvegardé : %s | registry version %s", args.output, version
        )


if __name__ == "__main__":
    main()
