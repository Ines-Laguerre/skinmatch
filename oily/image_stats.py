"""Statistiques d'image suivies par Evidently pour détecter le data drift."""

import cv2
import numpy as np
from PIL import Image


def compute_image_stats(image: Image.Image) -> dict[str, float]:
    """Luminosité, contraste, netteté, couleur moyenne (0-1) et taille d'une image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    return {
        "brightness": float(gray.mean() / 255.0),
        "contrast": float(gray.std() / 255.0),
        # Variance du laplacien : chute quand l'image est floue.
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "mean_r": float(rgb[..., 0].mean()),
        "mean_g": float(rgb[..., 1].mean()),
        "mean_b": float(rgb[..., 2].mean()),
        "width": float(width),
        "height": float(height),
    }
