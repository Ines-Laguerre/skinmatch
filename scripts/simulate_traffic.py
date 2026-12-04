"""Simule du trafic sur l'API oily pour la démonstration du monitoring (photos normales, sombres ou floues)."""

import argparse
import io
import logging
import random
from pathlib import Path

import requests
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "raw" / "skin_images" / "generated_dataset"
DEFAULT_URL = "https://ineslgr-glowup-oily.hf.space/predict"
CLASSES = ("dry", "normal", "oily")
# Altérations qui imitent des conditions réelles : photo prise dans le noir, photo floue.
TRANSFORMS = {
    "normal": lambda image: image,
    "dark": lambda image: ImageEnhance.Brightness(image).enhance(0.5),
    "blur": lambda image: image.filter(ImageFilter.GaussianBlur(radius=3)),
}


def sample_images(data_dir: Path, n: int, seed: int) -> list[Path]:
    paths = sorted(p for c in CLASSES for p in (data_dir / c).iterdir() if p.is_file())
    return random.Random(seed).sample(paths, n)


def to_png(image: Image.Image) -> bytes:
    """PNG, sans perte : la compression JPEG modifierait à elle seule netteté et couleurs."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--mode", choices=TRANSFORMS, default="normal")
    parser.add_argument("-n", type=int, default=10, help="Nombre de photos envoyées.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    for path in sample_images(args.data_dir, args.n, args.seed):
        image = TRANSFORMS[args.mode](Image.open(path).convert("RGB"))
        response = requests.post(
            args.url,
            files={"file": ("image.png", to_png(image), "image/png")},
            timeout=120,
        )
        response.raise_for_status()
        logger.info("%s → %s", args.mode, response.json())


if __name__ == "__main__":
    main()
