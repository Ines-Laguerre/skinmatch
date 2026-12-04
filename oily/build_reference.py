"""Construit les données de référence du monitoring : stats d'image et prédictions sur val + test."""

import argparse
import csv
import logging
from pathlib import Path

from dataset import DEFAULT_DATA_DIR, list_samples, split_samples
from image_stats import compute_image_stats
from PIL import Image
from predict import load_model, predict_image

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    Path(__file__).resolve().parent
    / "models"
    / "mobilenetv2_generated_dataset_oily_dry_normal_v1.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "logger" / "reference.csv"
# Mêmes champs que les logs de prédiction ; la taille est exclue (fixe pour les images générées).
STAT_COLUMNS = ["brightness", "contrast", "sharpness", "mean_r", "mean_g", "mean_b"]
COLUMNS = [*STAT_COLUMNS, "prediction", "confidence", "face_detected"]


def reference_row(model, path: Path) -> dict:
    image = Image.open(path).convert("RGB")
    stats = compute_image_stats(image)
    result = predict_image(model, image, device="cpu", use_face_detection=True)
    return {
        **{name: stats[name] for name in STAT_COLUMNS},
        "prediction": result["class"],
        "confidence": result["confidence"],
        "face_detected": result["face_detected"],
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = split_samples(*list_samples(args.data_dir), args.seed)
    # Images jamais vues à l'entraînement : leurs prédictions reflètent le comportement servi.
    paths = splits["val"][0] + splits["test"][0]
    model, _ = load_model(str(args.model), device="cpu")
    rows = [reference_row(model, path) for path in paths]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("%d lignes de référence écrites dans %s", len(rows), args.output)


if __name__ == "__main__":
    main()
