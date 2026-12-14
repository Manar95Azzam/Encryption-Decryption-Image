"""Create test images in dataset/ if there are fewer than 6 images there.

All images are drawn with code (fixed random seed, so always the same) and
saved as lossless PNG. Existing files are never overwritten.
"""
from pathlib import Path

import cv2
import numpy as np

DATASET = Path(__file__).resolve().parent / "dataset"
EXTENSIONS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}
MIN_IMAGES = 6


def _soften(img, rng, noise=3):
    """Blur and add a little noise, so the drawing behaves more like a photo."""
    img = cv2.GaussianBlur(img.astype(np.float64), (0, 0), 1.5)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _scene(height, width, rng):
    """A simple colour scene (BGR): sky, sun, hills and a house."""
    ramp = np.linspace(0, 1, height)[:, None, None]
    sky = (1 - ramp) * np.array([230, 160, 90]) + ramp * np.array([250, 225, 200])
    img = np.repeat(sky, width, axis=1).astype(np.uint8)
    cv2.circle(img, (width * 3 // 4, height // 4), height // 9, (40, 210, 250), -1)
    cv2.ellipse(img, (width // 4, height), (width // 2, height // 2), 0, 180, 360, (60, 140, 70), -1)
    cv2.ellipse(img, (width * 4 // 5, height), (width // 2, height // 3), 0, 180, 360, (40, 110, 50), -1)
    x0, y0 = width * 3 // 10, height * 11 // 20
    x1, y1 = width // 2, height * 3 // 4
    cv2.rectangle(img, (x0, y0), (x1, y1), (70, 120, 200), -1)
    roof = np.array([[x0 - 10, y0], [(x0 + x1) // 2, y0 - height // 8], [x1 + 10, y0]])
    cv2.fillPoly(img, [roof], (40, 40, 160))
    return _soften(img, rng)


def build_images():
    """Return {file name: image}."""
    rng = np.random.default_rng(2026)

    gray = cv2.cvtColor(_scene(256, 256, rng), cv2.COLOR_BGR2GRAY)
    color = _scene(512, 512, rng)
    wide = _scene(240, 400, rng)

    y, x = np.mgrid[0:256, 0:256]
    gradient = ((x + y) // 2).astype(np.uint8)

    checker = (((x // 8) + (y // 8)) % 2 * 160 + 40).astype(np.float64)
    texture = np.clip(checker + rng.normal(0, 30, checker.shape), 0, 255).astype(np.uint8)

    # Same scene squeezed into the narrow range 100..150.
    low_contrast = (100 + gray.astype(np.uint16) * 50 // 255).astype(np.uint8)

    # Alpha fades from opaque (top) to half transparent (bottom).
    alpha = np.repeat(np.linspace(255, 128, 256).astype(np.uint8)[:, None], 256, axis=1)
    rgba = np.dstack([_scene(256, 256, rng), alpha])

    return {
        "gray_square.png": gray,
        "rgb_square.png": color,
        "rgb_wide.png": wide,
        "gradient.png": gradient,
        "texture.png": texture,
        "low_contrast.png": low_contrast,
        "rgba_transparent.png": rgba,
    }


def main():
    DATASET.mkdir(exist_ok=True)
    existing = [p for p in DATASET.iterdir() if p.suffix.lower() in EXTENSIONS]
    if len(existing) >= MIN_IMAGES:
        print(f"dataset/ already has {len(existing)} images, nothing to do")
        return
    for name, img in build_images().items():
        path = DATASET / name
        if path.exists():
            print(f"kept existing {name}")
            continue
        if not cv2.imwrite(str(path), img):
            raise OSError(f"could not write {path}")
        print(f"created {name} {img.shape}")


if __name__ == "__main__":
    main()
