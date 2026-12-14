"""Keyed image encryption: pixel permutation + XOR diffusion.

Confusion  : hide the link between the picture and its content by moving every
             pixel to a secret position (permutation). Pixel VALUES do not
             change, so the histogram stays the same.
Diffusion  : change the pixel VALUES with a secret key stream (XOR), so the
             histogram becomes flat.

One round = permutation, then diffusion. Images are uint8 arrays of shape
(H, W) or (H, W, C) with C in {1, 3, 4}. Output shape and dtype equal input.

This is an educational cipher. It is not a replacement for AES.
"""
import hashlib

import numpy as np

MODES = ("xor", "chained")

# Each round needs two independent random streams.
PERMUTE_STREAM = 0
DIFFUSE_STREAM = 1


# ---------------------------------------------------------------- validation
def _check_key(key):
    if not isinstance(key, str) or key == "":
        raise ValueError("key must be a non-empty string")


def _check_image(img):
    if not isinstance(img, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if img.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8, got {img.dtype}")
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got {img.ndim}D")
    if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
        raise ValueError(f"image must have 1, 3 or 4 channels, got {img.shape[2]}")
    if img.size == 0:
        raise ValueError("image is empty")


def _check_rounds(rounds):
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be an integer >= 1")


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


# ---------------------------------------------------------------- key
def derive_seed(key: str) -> int:
    """Turn the text key into a 256-bit integer seed using SHA-256."""
    _check_key(key)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest, "big")


def _round_rng(seed, round_index, stream):
    """Random generator for one round and one purpose (the "sub-seed")."""
    return np.random.default_rng([seed, round_index, stream])


# ---------------------------------------------------------------- one round
def _permutation(img, seed, round_index):
    """Secret order of the H*W pixel positions for this round."""
    n_pixels = img.shape[0] * img.shape[1]
    return _round_rng(seed, round_index, PERMUTE_STREAM).permutation(n_pixels)


def _move_pixels(img, order):
    """New pixel i = old pixel order[i]. All channels of a pixel move together."""
    pixels = img.reshape(img.shape[0] * img.shape[1], -1)  # one row per pixel
    return pixels[order].reshape(img.shape)


def _key_stream(size, seed, round_index):
    """One secret random byte for every byte of the image."""
    rng = _round_rng(seed, round_index, DIFFUSE_STREAM)
    return rng.integers(0, 256, size=size, dtype=np.uint8)


def _diffuse_round(img, seed, round_index, mode):
    plain = img.reshape(-1)
    mixed = plain ^ _key_stream(plain.size, seed, round_index)
    if mode == "chained":
        # C[i] = P[i] ^ K[i] ^ C[i-1], with C[-1] = 0.
        # Unrolled, C[i] is the running XOR of (P ^ K) from 0 to i.
        mixed = np.bitwise_xor.accumulate(mixed)
    return mixed.reshape(img.shape)


def _inverse_diffuse_round(img, seed, round_index, mode):
    cipher = img.reshape(-1)
    plain = cipher ^ _key_stream(cipher.size, seed, round_index)
    if mode == "chained":
        # P[i] = C[i] ^ K[i] ^ C[i-1]. All of C is known, so no loop is needed.
        plain[1:] ^= cipher[:-1]
    return plain.reshape(img.shape)


# ---------------------------------------------------------------- public API
def permute(img, key, rounds=1):
    """Shuffle pixel positions, `rounds` times."""
    _check_image(img)
    _check_rounds(rounds)
    seed = derive_seed(key)
    for r in range(rounds):
        img = _move_pixels(img, _permutation(img, seed, r))
    return img


def inverse_permute(img, key, rounds=1):
    """Undo permute(): last round first."""
    _check_image(img)
    _check_rounds(rounds)
    seed = derive_seed(key)
    for r in reversed(range(rounds)):
        # argsort of a permutation is its inverse permutation.
        img = _move_pixels(img, np.argsort(_permutation(img, seed, r)))
    return img


def diffuse(img, key, rounds=1, mode="xor"):
    """Change pixel values with the key stream, `rounds` times."""
    _check_image(img)
    _check_rounds(rounds)
    _check_mode(mode)
    seed = derive_seed(key)
    for r in range(rounds):
        img = _diffuse_round(img, seed, r, mode)
    return img


def inverse_diffuse(img, key, rounds=1, mode="xor"):
    """Undo diffuse(): last round first."""
    _check_image(img)
    _check_rounds(rounds)
    _check_mode(mode)
    seed = derive_seed(key)
    for r in reversed(range(rounds)):
        img = _inverse_diffuse_round(img, seed, r, mode)
    return img


def encrypt(img, key, rounds=1, mode="xor", return_stages=False):
    """Encrypt an image.

    Returns the encrypted image, or (scrambled, encrypted) when return_stages
    is True. `scrambled` is the image after the first permutation only.
    """
    _check_image(img)
    _check_rounds(rounds)
    _check_mode(mode)
    seed = derive_seed(key)
    out = img
    scrambled = None
    for r in range(rounds):
        out = _move_pixels(out, _permutation(out, seed, r))   # confusion
        if r == 0:
            scrambled = out
        out = _diffuse_round(out, seed, r, mode)              # diffusion
    if return_stages:
        return scrambled, out
    return out


def decrypt(enc, key, rounds=1, mode="xor"):
    """Decrypt an image made by encrypt() with the same key, rounds and mode.

    Encryption did: permute, then diffuse, for rounds 0, 1, 2 ...
    To undo it we go backwards: last round first, and inside a round the
    diffusion (done last) is removed first. Like taking off shoes, then socks.
    """
    _check_image(enc)
    _check_rounds(rounds)
    _check_mode(mode)
    seed = derive_seed(key)
    out = enc
    for r in reversed(range(rounds)):
        out = _inverse_diffuse_round(out, seed, r, mode)
        out = _move_pixels(out, np.argsort(_permutation(out, seed, r)))
    return out
