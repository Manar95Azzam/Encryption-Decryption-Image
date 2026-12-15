"""Helpers for app.py. No Streamlit code here, so they can be tested alone.

Images are uint8 NumPy arrays in OpenCV order (BGR / BGRA), the same order
crypto_core and metrics use.
"""
import csv
import hashlib
import io
import math
from dataclasses import dataclass

import cv2
import numpy as np

import crypto_core as cc
import metrics

CSS = """
<style>
.block-container { padding-top: 2.4rem; max-width: 1180px; }
h1 { font-weight: 650; letter-spacing: -0.02em; margin-bottom: 0; }
.subtitle { color: #5b6b6b; margin: 0.2rem 0 1.4rem 0; }
[data-testid="stSidebar"] { border-right: 1px solid #e3eaea; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; border-color: #e3eaea; }
[data-testid="stMetricValue"] { font-size: 1.6rem; }
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; padding: 0.45rem 1.4rem; }
[data-testid="stFileUploader"] section { border-radius: 14px; }
</style>
"""


class UserError(Exception):
    """A problem the user can fix. The message is shown on screen as it is."""


# ---------------------------------------------------------------- loading
def load_image(data, large_side=2000):
    """Decode uploaded bytes. Returns (uint8 image, list of warning texts)."""
    if not data:
        raise UserError("The file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise UserError("This file could not be read as an image. "
                        "It may be damaged or not a real PNG, JPG or BMP.")
    notes = []
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
        notes.append("This is a 16-bit image. It was converted to 8-bit, "
                     "so it may look slightly different from the file.")
    elif img.dtype != np.uint8:
        raise UserError(f"Images with {img.dtype} values are not supported. Use an 8-bit image.")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise UserError("Only grayscale, RGB and RGBA images are supported.")
    if min(img.shape[:2]) < 2:
        raise UserError("The image is too small. It must be at least 2 x 2 pixels.")
    if max(img.shape[:2]) > large_side:
        notes.append(f"This image is larger than {large_side} pixels on one side. "
                     "Processing may be slow.")
    return np.ascontiguousarray(img), notes


def describe(img):
    """Short text such as '512 x 512, RGB'."""
    kind = "grayscale" if img.ndim == 2 else {3: "RGB", 4: "RGBA"}[img.shape[2]]
    return f"{img.shape[1]} x {img.shape[0]}, {kind}"


def to_display(img, show_alpha=True):
    """BGR(A) -> RGB(A) for st.image. Grayscale stays as it is."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 3:
        return np.ascontiguousarray(img[:, :, ::-1])
    order = [2, 1, 0, 3] if show_alpha else [2, 1, 0]
    return np.ascontiguousarray(img[:, :, order])


def png_bytes(img):
    """Lossless PNG file content. Encrypted images must never be saved as JPG."""
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise UserError("The image could not be converted to PNG.")
    return buffer.tobytes()


# ---------------------------------------------------------------- keys
def wrong_key(key):
    """The same key with its last character changed."""
    return key[:-1] + ("x" if key[-1] != "x" else "y")


def key_digest(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- work
@dataclass
class EncryptResult:
    original: np.ndarray
    scrambled: np.ndarray
    encrypted: np.ndarray
    decrypted: np.ndarray
    histogram_png: bytes
    mse: float
    entropy_original: float
    entropy_encrypted: float
    corr_original: dict
    corr_encrypted: dict
    npcr: float
    uaci: float
    encrypt_ms: float
    decrypt_ms: float


def run_encrypt(img, key, rounds, mode):
    """Encrypt, decrypt again and measure everything the Analysis tab shows."""
    (scrambled, enc), encrypt_ms = metrics.time_ms(cc.encrypt, img, key, rounds, mode, True)
    dec, decrypt_ms = metrics.time_ms(cc.decrypt, enc, key, rounds, mode)
    other = cc.encrypt(img, wrong_key(key), rounds, mode)  # key changed by one character
    npcr, uaci = metrics.npcr_uaci(enc, other)
    histograms = io.BytesIO()
    metrics.plot_histograms(img, enc, dec, histograms)
    return EncryptResult(
        original=img, scrambled=scrambled, encrypted=enc, decrypted=dec,
        histogram_png=histograms.getvalue(), mse=metrics.mse(img, dec),
        entropy_original=metrics.entropy(img), entropy_encrypted=metrics.entropy(enc),
        corr_original=metrics.correlation_all(img), corr_encrypted=metrics.correlation_all(enc),
        npcr=npcr, uaci=uaci, encrypt_ms=encrypt_ms, decrypt_ms=decrypt_ms)


def run_decrypt(enc, key, rounds, mode):
    """Returns (decrypted image, milliseconds)."""
    return metrics.time_ms(cc.decrypt, enc, key, rounds, mode)


# ---------------------------------------------------------------- display
def fmt(value, digits=4):
    """Number as text. nan (undefined correlation) becomes n/a."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def results_csv(result, rounds, mode):
    """The Analysis numbers as CSV text. The key is never included."""
    rows = [
        ("image", describe(result.original)),
        ("rounds", rounds),
        ("mode", mode),
        ("mse_correct_key", result.mse),
        ("entropy_original_bits", fmt(result.entropy_original)),
        ("entropy_encrypted_bits", fmt(result.entropy_encrypted)),
    ]
    for d, name in (("h", "horizontal"), ("v", "vertical"), ("d", "diagonal")):
        rows.append((f"correlation_{name}_original", fmt(result.corr_original[d])))
        rows.append((f"correlation_{name}_encrypted", fmt(result.corr_encrypted[d])))
    rows += [
        ("npcr_percent_1_char_key_change", fmt(result.npcr, 3)),
        ("uaci_percent_1_char_key_change", fmt(result.uaci, 3)),
        ("encrypt_ms", fmt(result.encrypt_ms, 2)),
        ("decrypt_ms", fmt(result.decrypt_ms, 2)),
    ]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["metric", "value"])
    writer.writerows(rows)
    return out.getvalue()