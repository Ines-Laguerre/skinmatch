import numpy as np
from image_stats import compute_image_stats
from PIL import Image, ImageEnhance, ImageFilter


def noise_image() -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 256, (64, 48, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_returns_size():
    stats = compute_image_stats(noise_image())
    assert (stats["width"], stats["height"]) == (48, 64)


def test_darker_image_has_lower_brightness():
    image = noise_image()
    darker = ImageEnhance.Brightness(image).enhance(0.5)
    assert (
        compute_image_stats(darker)["brightness"]
        < compute_image_stats(image)["brightness"]
    )


def test_blurred_image_has_lower_sharpness():
    image = noise_image()
    blurred = image.filter(ImageFilter.GaussianBlur(radius=2))
    assert (
        compute_image_stats(blurred)["sharpness"]
        < compute_image_stats(image)["sharpness"]
    )
