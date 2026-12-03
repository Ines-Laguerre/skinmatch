"""Entraînement du modèle de type de peau (dry / normal / oily)."""

import argparse
import copy
import logging
import random
import time
from collections import Counter
from pathlib import Path

import torch
from mobilenetv2 import CLASS_NAMES, build_model
from PIL import Image, ImageFilter
from predict import preprocess_image
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T
from transforms import get_inference_transforms

logger = logging.getLogger(__name__)

OILY_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = (
    OILY_DIR.parent / "data" / "raw" / "skin_images" / "generated_dataset"
)
# Nom distinct du modèle servi par l'API, pour ne jamais l'écraser par erreur.
DEFAULT_OUTPUT = OILY_DIR / "models" / "mobilenetv2_oily_train_script.pt"
IMAGE_EXTENSIONS = {".png", ".jpg"}
# Repris du notebook (point 4 de l'EDA) : flou anti-biais appliqué à dry et normal uniquement.
BLURRED_LABELS = {CLASS_NAMES.index("dry"), CLASS_NAMES.index("normal")}

Split = tuple[list[Path], list[int]]


def list_samples(data_dir: Path) -> Split:
    """Liste les images de chaque classe, triées pour un ordre identique sur toutes les machines."""
    paths: list[Path] = []
    labels: list[int] = []
    for label, class_name in enumerate(CLASS_NAMES):
        files = sorted(
            p
            for p in (data_dir / class_name).iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        paths.extend(files)
        labels.extend([label] * len(files))
    return paths, labels


def split_samples(paths: list[Path], labels: list[int], seed: int) -> dict[str, Split]:
    """Split stratifié 70 / 15 / 15, comme le notebook."""
    train_p, rest_p, train_l, rest_l = train_test_split(
        paths, labels, test_size=0.3, stratify=labels, random_state=seed
    )
    val_p, test_p, val_l, test_l = train_test_split(
        rest_p, rest_l, test_size=0.5, stratify=rest_l, random_state=seed
    )
    return {
        "train": (train_p, train_l),
        "val": (val_p, val_l),
        "test": (test_p, test_l),
    }


def preprocess_all(paths: list[Path]) -> list[Image.Image]:
    """Applique une seule fois le prétraitement de l'API (détection, recadrage, resize)."""
    return [preprocess_image(Image.open(p).convert("RGB")) for p in paths]


def train_transforms() -> T.Compose:
    return T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            get_inference_transforms(),
        ]
    )


class SkinDataset(Dataset):
    def __init__(
        self, images: list[Image.Image], labels: list[int], augment: bool
    ) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment
        self.transform = train_transforms() if augment else get_inference_transforms()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image, label = self.images[idx], self.labels[idx]
        if self.augment and label in BLURRED_LABELS and random.random() > 0.5:
            image = image.filter(ImageFilter.GaussianBlur(radius=1))
        return self.transform(image), label


def describe_splits(splits: dict[str, Split]) -> None:
    for name, (paths, labels) in splits.items():
        counts = Counter(CLASS_NAMES[label] for label in labels)
        logger.info(
            "%-5s : %d images %s", name, len(paths), dict(sorted(counts.items()))
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_pretrained_model() -> nn.Module:
    """Architecture de l'API, backbone initialisé avec les poids ImageNet et gelé."""
    model = build_model(freeze_backbone=True)
    imagenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.features.load_state_dict(imagenet.features.state_dict())
    return model


def make_loaders(splits: dict[str, Split], batch_size: int) -> dict[str, DataLoader]:
    loaders = {}
    for name, (paths, labels) in splits.items():
        dataset = SkinDataset(preprocess_all(paths), labels, augment=name == "train")
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=name == "train"
        )
    return loaders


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
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_f1


def save_checkpoint(model: nn.Module, path: Path, metadata: dict) -> None:
    """Même format que le notebook : chargeable par `predict.load_model`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--dry-run", action="store_true", help="Affiche le split sans entraîner."
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    set_seed(args.seed)
    splits = split_samples(*list_samples(args.data_dir), args.seed)
    describe_splits(splits)
    if args.dry_run:
        return

    device = resolve_device()
    start = time.perf_counter()
    loaders = make_loaders(splits, args.batch_size)
    model = build_pretrained_model().to(device)
    best_val_f1 = fit(model, loaders, args.epochs, args.lr, device)
    test_metrics = compute_metrics(*predict_loader(model, loaders["test"], device))
    logger.info(
        "Durée %.0f s sur %s | val F1 %.4f | test %s",
        time.perf_counter() - start,
        device,
        best_val_f1,
        {k: round(v, 3) for k, v in test_metrics.items()},
    )
    save_checkpoint(
        model,
        args.output,
        {
            "architecture": "MobileNetV2",
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
        },
    )
    logger.info("Modèle sauvegardé : %s", args.output)


if __name__ == "__main__":
    main()
