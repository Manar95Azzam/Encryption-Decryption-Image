"""Tests for crypto_core.py and metrics.py. Run with: py -m pytest -v"""
import cv2
import numpy as np
import pytest

import crypto_core as cc
import metrics

KEY = "mykey123"
WRONG_KEY = "mykey124"  # one character different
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
