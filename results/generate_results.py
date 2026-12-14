"""Produce everything in results/ from the images in dataset/.

    py results/generate_results.py          all figures, tables and terminal images
    py results/generate_results.py --demo   short demo printed in the terminal
"""
import subprocess
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
ROOT = RESULTS.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from matplotlib.figure import Figure

import crypto_core as cc
import metrics

KEY = "mykey123"
WRONG_KEY = "mykey124"  # one character different
ROUNDS_TESTED = (1, 2)
FIGURE_ROUNDS = 1       # settings used for the saved images and figures
FIGURE_MODE = "xor"

DEMO_IMAGE = "rgb_square.png"
DEMO_KEY = KEY
DEMO_WRONG_KEY = WRONG_KEY
DEMO_ROUNDS = 1
DEMO_MODE = "xor"

EXTENSIONS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}
IMAGES = RESULTS / "images"
TABLES = RESULTS / "tables"
SCREENSHOTS = RESULTS / "screenshots"


def load_dataset():
    images = []
    for path in sorted((ROOT / "dataset").iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype != np.uint8:
            print(f"skipped {path.name}: not a readable 8-bit image")
            continue
        images.append((path.stem, img))
    if not images:
        raise SystemExit("dataset/ is empty, run: py make_dataset.py")
    return images


def save(name, img):
    if not cv2.imwrite(str(IMAGES / name), img):
        raise OSError(f"could not write {name}")


def table(name, rows):
    metrics.results_table(rows, TABLES / f"{name}.csv", TABLES / f"{name}.md")


def run_experiments(images):
    mse_rows, entropy_rows, corr_rows, npcr_rows, time_rows = [], [], [], [], []
    cc.decrypt(cc.encrypt(images[0][1], KEY), KEY)  # warm-up, so timings are fair
    for name, img in images:
        for rounds in ROUNDS_TESTED:
            for mode in cc.MODES:
                setting = {"image": name, "shape": "x".join(map(str, img.shape)),
                           "rounds": rounds, "mode": mode}
                enc, enc_ms = metrics.time_ms(cc.encrypt, img, KEY, rounds, mode)
                dec, dec_ms = metrics.time_ms(cc.decrypt, enc, KEY, rounds, mode)
                wrong = cc.decrypt(enc, WRONG_KEY, rounds, mode)
                other = cc.encrypt(img, WRONG_KEY, rounds, mode)

                correct_mse, wrong_mse = metrics.mse(img, dec), metrics.mse(img, wrong)
                if correct_mse != 0 or wrong_mse == 0:
                    raise SystemExit(f"FAILED on {setting}: {correct_mse=}, {wrong_mse=}")
                mse_rows.append({**setting, "mse_correct_key": correct_mse,
                                 "mse_wrong_key": round(wrong_mse, 2)})
                entropy_rows.append({**setting,
                                     "entropy_original": round(metrics.entropy(img), 4),
                                     "entropy_encrypted": round(metrics.entropy(enc), 4)})
                before, after = metrics.correlation_all(img), metrics.correlation_all(enc)
                corr_rows.append({**setting,
                                  **{f"original_{d}": round(v, 4) for d, v in before.items()},
                                  **{f"encrypted_{d}": round(v, 4) for d, v in after.items()}})
                npcr, uaci = metrics.npcr_uaci(enc, other)
                npcr_rows.append({**setting, "npcr_percent": round(npcr, 3),
                                  "uaci_percent": round(uaci, 3)})
                time_rows.append({**setting, "encrypt_ms": round(enc_ms, 2),
                                  "decrypt_ms": round(dec_ms, 2)})

        # Images and figures for one setting.
        scrambled, enc = cc.encrypt(img, KEY, FIGURE_ROUNDS, FIGURE_MODE, return_stages=True)
        dec = cc.decrypt(enc, KEY, FIGURE_ROUNDS, FIGURE_MODE)
        wrong = cc.decrypt(enc, WRONG_KEY, FIGURE_ROUNDS, FIGURE_MODE)
        save(f"{name}_encrypted.png", enc)
        save(f"{name}_decrypted.png", dec)
        metrics.plot_histograms(img, enc, dec, IMAGES / f"{name}_histograms.png")
        metrics.make_comparison_figure(img, scrambled, enc, dec, wrong,
                                       IMAGES / f"{name}_comparison.png")
        print(f"done {name}")

    table("mse", mse_rows)
    table("entropy", entropy_rows)
    table("correlation", corr_rows)
    table("npcr_uaci", npcr_rows)
    table("runtime", time_rows)


def key_sensitivity_figure(img):
    enc = cc.encrypt(img, KEY)
    right = cc.decrypt(enc, KEY)
    wrong = cc.decrypt(enc, WRONG_KEY)
    panels = [
        (img, "Original"),
        (enc, f'Encrypted with "{KEY}"'),
        (right, f'Decrypted with "{KEY}"\nMSE = {metrics.mse(img, right):.0f}'),
        (wrong, f'Decrypted with "{WRONG_KEY}"\nMSE = {metrics.mse(img, wrong):.0f}'),
    ]
    fig = Figure(figsize=(16, 4.8), layout="constrained")
    for ax, (panel, title) in zip(fig.subplots(1, 4), panels):
        metrics._show(ax, panel, title)
    fig.savefig(IMAGES / "key_sensitivity.png", dpi=130)


def demo():
    path = ROOT / "dataset" / DEMO_IMAGE
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    enc, enc_ms = metrics.time_ms(cc.encrypt, img, DEMO_KEY, DEMO_ROUNDS, DEMO_MODE)
    dec, dec_ms = metrics.time_ms(cc.decrypt, enc, DEMO_KEY, DEMO_ROUNDS, DEMO_MODE)
    wrong = cc.decrypt(enc, DEMO_WRONG_KEY, DEMO_ROUNDS, DEMO_MODE)
    print(f"image      : {DEMO_IMAGE} {img.shape} {img.dtype}")
    print(f"key        : {DEMO_KEY!r}   rounds: {DEMO_ROUNDS}   mode: {DEMO_MODE}")
    print(f"seed       : {str(cc.derive_seed(DEMO_KEY))[:24]}... (from SHA-256)")
    print(f"encrypt    : {enc_ms:.1f} ms")
    print(f"decrypt    : {dec_ms:.1f} ms")
    print(f"MSE right key : {metrics.mse(img, dec)}")
    print(f"MSE wrong key : {metrics.mse(img, wrong):.2f}   ({DEMO_WRONG_KEY!r})")
    print(f"entropy    : original {metrics.entropy(img):.4f} -> encrypted {metrics.entropy(enc):.4f}")
    for label, picture in (("original ", img), ("encrypted", enc)):
        values = metrics.correlation_all(picture)
        print(f"corr {label}: " + "  ".join(f"{d}={v:+.4f}" for d, v in values.items()))


def text_to_png(text, path):
    """Draw terminal output as light monospaced text on a dark background."""
    lines = text.rstrip().splitlines()
    width = max(len(line) for line in lines) * 0.0835 + 0.4
    height = len(lines) * 0.19 + 0.4
    fig = Figure(figsize=(width, height), facecolor="#1e1e1e")
    fig.text(0.2 / width, 1 - 0.2 / height, "\n".join(lines), va="top", ha="left",
             family="DejaVu Sans Mono", fontsize=10, color="#e6e6e6",
             linespacing=1.35, parse_math=False)
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())


def terminal_image(command, shown_as, path):
    """Run a real command and render what it printed."""
    done = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True)
    text_to_png(f"> {shown_as}\n{done.stdout}{done.stderr}", path)
    if done.returncode != 0:
        raise SystemExit(f"command failed: {shown_as}\n{done.stdout}{done.stderr}")


def main():
    for folder in (IMAGES, TABLES, SCREENSHOTS):
        folder.mkdir(exist_ok=True)
    images = load_dataset()
    run_experiments(images)
    colour = [img for _, img in images if img.ndim == 3]
    key_sensitivity_figure(colour[0] if colour else images[0][1])
    terminal_image(["-m", "pytest", "-v", "--no-header", "-p", "no:cacheprovider",
                    "test_crypto_and_metrics.py"],
                   "py -m pytest -v test_crypto_and_metrics.py",
                   SCREENSHOTS / "test_run.png")
    terminal_image([str(Path(__file__).resolve()), "--demo"],
                   "py results/generate_results.py --demo",
                   SCREENSHOTS / "demo_run.png")
    print("all results written to results/")


if __name__ == "__main__":
    demo() if "--demo" in sys.argv else main()
