"""Données d'entraînement du modèle de type de peau : liste, split, prétraitement, DataLoaders."""

import logging
import random
from collections import Counter
from pathlib import Path

import torch
from mobilenetv2 import CLASS_NAMES
from PIL import Image, ImageFilter
from predict import preprocess_image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transforms import get_inference_transforms

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "skin_images"
    / "generated_dataset"
)
IMAGE_EXTENSIONS = {".png", ".jpg"}
# Repris du notebook (point 4 de l'EDA) : flou anti-biais appliqué à dry et normal uniquement.
BLURRED_LABELS = {CLASS_NAMES.index("dry"), CLASS_NAMES.index("normal")}

Split = tuple[list[Path], list[int]]


def list_samples(data_dir: Path) -> Split:
    """Liste les images de chaque classe, triées pour un ordre identique sur toutes les machines."""
    paths: list[Path] = []
    labels: list[int] = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            continue
        files = sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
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


def add_extra_samples(splits: dict[str, Split], extra_dir: Path) -> dict[str, Split]:
    """Ajoute des images labellisées (réentraînement) au train uniquement : val et test restent figés."""
    extra_paths, extra_labels = list_samples(extra_dir)
    train_paths, train_labels = splits["train"]
    return {
        **splits,
        "train": (train_paths + extra_paths, train_labels + extra_labels),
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
        self, images: list[Image.Image], labels: list[int], augment: bool, seed: int
    ) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment
        self.transform = train_transforms() if augment else get_inference_transforms()
        # Générateur dédié : les bibliothèques (MLflow…) qui tirent dans `random` ne le décalent pas.
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image, label = self.images[idx], self.labels[idx]
        if self.augment and label in BLURRED_LABELS and self.rng.random() > 0.5:
            image = image.filter(ImageFilter.GaussianBlur(radius=1))
        return self.transform(image), label


def describe_splits(splits: dict[str, Split]) -> None:
    for name, (paths, labels) in splits.items():
        counts = Counter(CLASS_NAMES[label] for label in labels)
        logger.info(
            "%-5s : %d images %s", name, len(paths), dict(sorted(counts.items()))
        )


def preprocess_splits(splits: dict[str, Split]) -> dict[str, list[Image.Image]]:
    return {name: preprocess_all(paths) for name, (paths, _) in splits.items()}


def make_loaders(
    splits: dict[str, Split],
    images: dict[str, list[Image.Image]],
    batch_size: int,
    seed: int,
) -> dict[str, DataLoader]:
    """Générateurs neufs à chaque appel : chaque candidat du tuning voit les mêmes tirages."""
    loaders = {}
    for name, (_, labels) in splits.items():
        train = name == "train"
        dataset = SkinDataset(images[name], labels, augment=train, seed=seed)
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders
