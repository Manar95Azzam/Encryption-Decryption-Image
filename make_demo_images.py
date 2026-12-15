"""Create 'unseen' test images in demo_unseen/ for the live demo.

These are NOT part of dataset/. Run:  py make_demo_images.py
"""
from pathlib import Path

import cv2
import numpy as np

from make_dataset import build_images

OUT = Path(__file__).resolve().parent / "demo_unseen"


def main():
    OUT.mkdir(exist_ok=True)
    base = build_images()
    rgb, gray = base["rgb_square.png"], base["gray_square.png"]

    # Lossy / other formats (the app must accept them)
    cv2.imwrite(str(OUT / "photo_like.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(OUT / "gray_photo.jpg"), gray)
    cv2.imwrite(str(OUT / "scene.bmp"), rgb)

    # RGBA logo: a coloured circle on a fully transparent background
    logo = np.zeros((200, 300, 4), np.uint8)
    logo[:, :, :3] = rgb[:200, :300]
    alpha = np.zeros((200, 300), np.uint8)
    cv2.circle(alpha, (150, 100), 80, 255, -1)
    logo[:, :, 3] = alpha
    cv2.imwrite(str(OUT / "logo_rgba.png"), logo)

    # Odd size, non-square
    cv2.imwrite(str(OUT / "odd_size_101x157.png"), rgb[:101, :157])

    # 16-bit image (the app converts it to 8-bit and shows a warning)
    cv2.imwrite(str(OUT / "gray_16bit.png"), gray.astype(np.uint16) * 257)

    # Big image (shows the "may be slow" warning and tests speed)
    cv2.imwrite(str(OUT / "large_2500x1800.png"), cv2.resize(rgb, (2500, 1800)))

    # Must be REJECTED politely
    cv2.imwrite(str(OUT / "too_small_1x50.png"), gray[:1, :50])
    (OUT / "corrupted.png").write_bytes(b"this is not a real image")
    (OUT / "empty.png").write_bytes(b"")
    print("created files in", OUT)


if __name__ == "__main__":
    main()