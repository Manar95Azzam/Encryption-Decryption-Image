"""Tests for crypto_core.py, metrics.py, and ui_helpers.py. Run with: py -m pytest -v"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import crypto_core as cc
import metrics
import ui_helpers as ui

KEY = "mykey123"
WRONG_KEY = "mykey124"  # one character different
DATASET = Path(__file__).resolve().parent / "dataset"
DATASET_FILES = sorted(DATASET.glob("*.png")) if DATASET.exists() else []
SHAPES = {
    "gray": (64, 64),
    "rgb": (64, 64, 3),
    "rgba": (64, 64, 4),
    "non_square": (48, 80, 3),
    "one_channel": (32, 40, 1),
}


def random_image(shape, seed=1):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


# ---------------------------------------------------------------- round trip
@pytest.mark.parametrize("mode", cc.MODES)
@pytest.mark.parametrize("rounds", [1, 2, 3])
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_round_trip(shape, rounds, mode):
    img = random_image(shape)
    before = img.copy()
    enc = cc.encrypt(img, KEY, rounds, mode)
    dec = cc.decrypt(enc, KEY, rounds, mode)
    assert enc.dtype == np.uint8 and dec.dtype == np.uint8
    assert enc.shape == shape and dec.shape == shape
    assert metrics.mse(img, dec) == 0
    assert metrics.mse(img, enc) > 0
    assert np.array_equal(img, before)  # input is not modified


@pytest.mark.parametrize("mode", cc.MODES)
@pytest.mark.parametrize("rounds", [1, 2])
def test_wrong_key_fails(rounds, mode):
    img = random_image((64, 64, 3))
    enc = cc.encrypt(img, KEY, rounds, mode)
    assert metrics.mse(img, cc.decrypt(enc, WRONG_KEY, rounds, mode)) > 0


@pytest.mark.parametrize("mode", cc.MODES)
def test_key_sensitivity_npcr(mode):
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    c1 = cc.encrypt(img, KEY, mode=mode)
    c2 = cc.encrypt(img, WRONG_KEY, mode=mode)
    npcr, uaci = metrics.npcr_uaci(c1, c2)
    assert npcr > 99
    assert 30 < uaci < 37


# ---------------------------------------------------------------- building blocks
def test_derive_seed_is_stable_and_key_dependent():
    assert cc.derive_seed(KEY) == cc.derive_seed(KEY)
    assert cc.derive_seed(KEY) != cc.derive_seed(WRONG_KEY)


@pytest.mark.parametrize("rounds", [1, 3])
def test_permutation_is_a_bijection(rounds):
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)  # every value once
    scrambled = cc.permute(img, KEY, rounds)
    assert not np.array_equal(scrambled, img)
    assert np.array_equal(np.sort(scrambled, axis=None), np.arange(256))
    assert np.array_equal(cc.inverse_permute(scrambled, KEY, rounds), img)


def test_permutation_moves_all_channels_together():
    img = random_image((32, 32, 4))
    scrambled = cc.permute(img, KEY)
    assert sorted(map(tuple, scrambled.reshape(-1, 4))) == sorted(map(tuple, img.reshape(-1, 4)))


@pytest.mark.parametrize("mode", cc.MODES)
def test_diffusion_inverse(mode):
    img = random_image((31, 17, 3))
    out = cc.diffuse(img, KEY, 2, mode)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.array_equal(cc.inverse_diffuse(out, KEY, 2, mode), img)


def test_chained_formula_matches_plain_loop():
    img = random_image((8, 8))
    key_stream = cc.diffuse(np.zeros_like(img), KEY).reshape(-1)  # 0 ^ K = K
    expected, previous = [], 0
    for p, k in zip(img.reshape(-1), key_stream):
        previous = int(p) ^ int(k) ^ previous
        expected.append(previous)
    assert cc.diffuse(img, KEY, mode="chained").reshape(-1).tolist() == expected


def test_chained_spreads_a_change_forward():
    img = random_image((32, 32))
    changed = img.copy()
    changed[0, 0] ^= 1
    for mode, expected_differences in (("xor", 1), ("chained", img.size)):
        a = cc.diffuse(img, KEY, mode=mode)
        b = cc.diffuse(changed, KEY, mode=mode)
        assert np.count_nonzero(a != b) == expected_differences


def test_return_stages():
    img = random_image((32, 32, 3))
    scrambled, enc = cc.encrypt(img, KEY, 2, return_stages=True)
    assert np.array_equal(scrambled, cc.permute(img, KEY))
    assert np.array_equal(enc, cc.encrypt(img, KEY, 2))


def test_png_save_and_reload_is_identical(tmp_path):
    for i, shape in enumerate([(40, 50), (40, 50, 3), (40, 50, 4)]):
        enc = cc.encrypt(random_image(shape), KEY)
        path = str(tmp_path / f"enc{i}.png")
        assert cv2.imwrite(path, enc)
        loaded = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        assert np.array_equal(loaded, enc)


# ---------------------------------------------------------------- invalid input
@pytest.mark.parametrize("bad", [
    np.zeros((8, 8), dtype=np.float64),
    np.zeros((8, 8), dtype=np.uint16),
    np.zeros(8, dtype=np.uint8),
    np.zeros((8, 8, 2), dtype=np.uint8),
    np.zeros((2, 8, 8, 3), dtype=np.uint8),
    np.zeros((0, 8), dtype=np.uint8),
    [[1, 2], [3, 4]],
    None,
], ids=["float", "uint16", "1d", "2_channels", "4d", "empty", "list", "none"])
def test_invalid_image(bad):
    for function in (cc.encrypt, cc.decrypt, cc.permute, cc.diffuse):
        with pytest.raises(ValueError):
            function(bad, KEY)


@pytest.mark.parametrize("key", ["", None, 123, b"bytes"])
def test_invalid_key(key):
    with pytest.raises(ValueError):
        cc.encrypt(random_image((8, 8)), key)


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"rounds": 1.5}, {"mode": "aes"}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        cc.encrypt(random_image((8, 8)), KEY, **kwargs)


# ---------------------------------------------------------------- metrics
def test_mse_known_value_without_uint8_wraparound():
    a = np.array([[0, 10]], dtype=np.uint8)
    b = np.array([[255, 10]], dtype=np.uint8)
    assert metrics.mse(a, b) == 255 ** 2 / 2


def test_entropy_limits():
    assert metrics.entropy(np.zeros((16, 16), dtype=np.uint8)) == 0
    every_value_once = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert metrics.entropy(every_value_once) == pytest.approx(8.0)


def test_correlation_smooth_versus_encrypted():
    y, x = np.mgrid[0:128, 0:128]
    smooth = (x + y).astype(np.uint8)
    for value in metrics.correlation_all(smooth).values():
        assert value > 0.99
    for value in metrics.correlation_all(cc.encrypt(smooth, KEY)).values():
        assert abs(value) < 0.1


def test_npcr_uaci_known_value():
    black = np.zeros((4, 4), dtype=np.uint8)
    white = np.full((4, 4), 255, dtype=np.uint8)
    assert metrics.npcr_uaci(black, white) == (100.0, 100.0)
    assert metrics.npcr_uaci(black, black) == (0.0, 0.0)


def test_time_ms_returns_result():
    result, ms = metrics.time_ms(sum, [1, 2, 3], repeat=2)
    assert result == 6 and ms >= 0


@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 3), (32, 32, 4)])
def test_figures_and_tables_are_written(tmp_path, shape):
    img = random_image(shape)
    metrics.plot_histograms(img, img, img, tmp_path / "hist.png")
    metrics.make_comparison_figure(img, img, img, img, img, tmp_path / "cmp.png")
    metrics.results_table([{"a": 1, "b": 2}], tmp_path / "t.csv", tmp_path / "t.md")
    for name in ("hist.png", "cmp.png", "t.csv", "t.md"):
        assert (tmp_path / name).stat().st_size > 0


# ---------------------------------------------------------------- extra edge cases
@pytest.mark.parametrize("mode", cc.MODES)
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1, 3), (2, 2, 4)])
def test_tiny_images_round_trip(shape, mode):
    img = random_image(shape)
    enc = cc.encrypt(img, KEY, 2, mode)
    assert np.array_equal(cc.decrypt(enc, KEY, 2, mode), img)


@pytest.mark.parametrize("value", [0, 255])
def test_constant_image_round_trip(value):
    img = np.full((20, 30, 3), value, dtype=np.uint8)
    assert metrics.mse(img, cc.decrypt(cc.encrypt(img, KEY), KEY)) == 0


def test_encryption_is_deterministic():
    img = random_image((32, 32, 3))
    assert np.array_equal(cc.encrypt(img, KEY), cc.encrypt(img, KEY))


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_wrong_key_fails_for_every_shape(shape):
    img = random_image(shape)
    enc = cc.encrypt(img, KEY)
    assert metrics.mse(img, cc.decrypt(enc, WRONG_KEY)) > 0


@pytest.mark.parametrize("mode", cc.MODES)
def test_wrong_rounds_or_mode_fails(mode):
    img = random_image((64, 64, 3))
    enc = cc.encrypt(img, KEY, 2, mode)
    other_mode = "chained" if mode == "xor" else "xor"
    assert metrics.mse(img, cc.decrypt(enc, KEY, 1, mode)) > 0
    assert metrics.mse(img, cc.decrypt(enc, KEY, 2, other_mode)) > 0


# ---------------------------------------------------------------- dataset
@pytest.mark.skipif(not DATASET_FILES, reason="dataset/ is empty, run make_dataset.py")
def test_dataset_is_diverse():
    images = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in DATASET_FILES]
    assert all(i is not None and i.dtype == np.uint8 for i in images)
    assert 6 <= len(images) <= 8
    assert any(i.ndim == 2 for i in images)                         # grayscale
    assert any(i.ndim == 3 and i.shape[2] == 3 for i in images)     # RGB
    assert any(i.ndim == 3 and i.shape[2] == 4 for i in images)     # RGBA
    assert any(i.shape[0] != i.shape[1] for i in images)            # non-square


@pytest.mark.skipif(not DATASET_FILES, reason="dataset/ is empty, run make_dataset.py")
@pytest.mark.parametrize("path", DATASET_FILES, ids=lambda p: p.name)
def test_dataset_images_round_trip(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    for mode in cc.MODES:
        enc = cc.encrypt(img, KEY, 2, mode)
        assert enc.shape == img.shape and enc.dtype == np.uint8
        assert metrics.mse(img, cc.decrypt(enc, KEY, 2, mode)) == 0
        assert metrics.mse(img, cc.decrypt(enc, WRONG_KEY, 2, mode)) > 0


# ---------------------------------------------------------------- ui_helpers (preprocessing)
def file_bytes(img, ext=".png"):
    ok, buffer = cv2.imencode(ext, img)
    assert ok
    return buffer.tobytes()


@pytest.mark.parametrize("shape", [(30, 40), (30, 40, 3), (30, 40, 4)])
def test_load_image_keeps_shape_dtype_and_values(shape):
    img = random_image(shape)
    loaded, notes = ui.load_image(file_bytes(img))
    assert loaded.dtype == np.uint8 and loaded.shape == shape
    assert np.array_equal(loaded, img) and notes == []


@pytest.mark.parametrize("data", [b"", b"this is not an image"], ids=["empty", "corrupt"])
def test_load_image_rejects_bad_files(data):
    with pytest.raises(ui.UserError):
        ui.load_image(data)


def test_load_image_rejects_too_small():
    with pytest.raises(ui.UserError):
        ui.load_image(file_bytes(random_image((1, 50))))


def test_load_image_converts_16_bit_with_warning():
    img16 = np.random.default_rng(2).integers(0, 65536, (20, 20), dtype=np.uint16)
    loaded, notes = ui.load_image(file_bytes(img16))
    assert loaded.dtype == np.uint8 and len(notes) == 1
    assert np.array_equal(loaded, (img16 >> 8).astype(np.uint8))


def test_load_image_large_image_warning():
    _, notes = ui.load_image(file_bytes(random_image((10, 30))), large_side=20)
    assert len(notes) == 1


def test_load_image_reads_jpg():
    loaded, _ = ui.load_image(file_bytes(random_image((32, 32, 3)), ".jpg"))
    assert loaded.shape == (32, 32, 3) and loaded.dtype == np.uint8


def test_describe_texts():
    assert ui.describe(random_image((20, 30))) == "30 x 20, grayscale"
    assert ui.describe(random_image((20, 30, 3))) == "30 x 20, RGB"
    assert ui.describe(random_image((20, 30, 4))) == "30 x 20, RGBA"


def test_to_display_swaps_only_blue_and_red():
    img = random_image((8, 8, 4))
    shown = ui.to_display(img)
    assert np.array_equal(shown[:, :, 0], img[:, :, 2])
    assert np.array_equal(shown[:, :, 2], img[:, :, 0])
    assert np.array_equal(shown[:, :, 3], img[:, :, 3])
    assert ui.to_display(img, show_alpha=False).shape == (8, 8, 3)


@pytest.mark.parametrize("key", [KEY, "x", "abcx"])
def test_wrong_key_differs_by_exactly_one_character(key):
    other = ui.wrong_key(key)
    assert len(other) == len(key)
    assert sum(a != b for a, b in zip(key, other)) == 1


@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 3), (20, 30, 4)])
def test_png_download_is_lossless(shape):
    enc = cc.encrypt(random_image(shape), KEY)
    loaded, _ = ui.load_image(ui.png_bytes(enc))
    assert np.array_equal(loaded, enc)


def test_fmt_handles_nan_and_none():
    assert ui.fmt(float("nan")) == "n/a" and ui.fmt(None) == "n/a"
    assert ui.fmt(0.12345, 2) == "0.12"


@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 3), (40, 50, 4)])
def test_ui_pipeline_end_to_end(shape):
    img = random_image(shape)
    result = ui.run_encrypt(img, KEY, 1, "xor")
    assert result.mse == 0 and np.array_equal(result.decrypted, img)
    assert result.entropy_encrypted > 7.5 and result.npcr > 99
    assert len(result.histogram_png) > 0
    dec, _ = ui.run_decrypt(result.encrypted, KEY, 1, "xor")
    assert np.array_equal(dec, img)
    wrong, _ = ui.run_decrypt(result.encrypted, ui.wrong_key(KEY), 1, "xor")
    assert metrics.mse(img, wrong) > 0


def test_ui_pipeline_on_constant_image_does_not_crash():
    result = ui.run_encrypt(np.zeros((30, 30, 3), dtype=np.uint8), KEY, 1, "xor")
    assert np.isnan(result.corr_original["h"])   # undefined correlation -> shown as n/a


def test_results_csv_never_contains_the_key():
    result = ui.run_encrypt(random_image((40, 50, 3)), KEY, 1, "xor")
    text = ui.results_csv(result, 1, "xor")
    assert text.startswith("metric,value") and "mse_correct_key" in text
    assert KEY not in text