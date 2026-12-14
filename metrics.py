"""Quality and security measurements for the image cipher, plus the figures.

Images are uint8 arrays. Colour images are expected in OpenCV order (BGR or
BGRA), which is what cv2.imread returns.
"""
import csv
import time

import numpy as np
from matplotlib.figure import Figure  # no pyplot, so no window or backend needed

# (row step, column step) to reach the neighbouring pixel
NEIGHBOUR = {"h": (0, 1), "v": (1, 0), "d": (1, 1)}


def _check_same_shape(a, b):
    if a.shape != b.shape:
        raise ValueError(f"images must have the same shape: {a.shape} != {b.shape}")


def _channels(img):
    """List of 2D channels. A grayscale image gives a list with one item."""
    if img.ndim == 2:
        return [img]
    return [img[:, :, c] for c in range(img.shape[2])]


def mse(a, b):
    """Mean squared error. 0 means the images are identical."""
    _check_same_shape(a, b)
    diff = a.astype(np.float64) - b.astype(np.float64)  # float avoids uint8 wrap-around
    return float(np.mean(diff ** 2))


def entropy(img):
    """Shannon entropy in bits, averaged over channels. Maximum is 8 for uint8."""
    values = []
    for channel in _channels(img):
        counts = np.bincount(channel.reshape(-1), minlength=256)
        p = counts[counts > 0] / channel.size
        values.append(np.sum(p * np.log2(1.0 / p)))
    return float(np.mean(values))


def adjacent_correlation(img, direction, n_samples=5000, seed=0):
    """Correlation between random pixels and their neighbours.

    direction: "h" (right), "v" (below) or "d" (diagonal). Averaged over
    channels. Constant channels (for example a fully opaque alpha) are skipped
    because correlation is undefined for them; if all are constant, gives nan.
    """
    if direction not in NEIGHBOUR:
        raise ValueError("direction must be 'h', 'v' or 'd'")
    dy, dx = NEIGHBOUR[direction]
    height, width = img.shape[:2]
    if height <= dy or width <= dx:
        raise ValueError("image is too small for this direction")

    rng = np.random.default_rng(seed)
    ys = rng.integers(0, height - dy, n_samples)
    xs = rng.integers(0, width - dx, n_samples)

    values = []
    for channel in _channels(img):
        first = channel[ys, xs].astype(np.float64)
        second = channel[ys + dy, xs + dx].astype(np.float64)
        if first.std() == 0 or second.std() == 0:
            continue
        values.append(np.corrcoef(first, second)[0, 1])
    return float(np.mean(values)) if values else float("nan")


def correlation_all(img):
    """Correlation in all three directions: {"h": .., "v": .., "d": ..}."""
    return {d: adjacent_correlation(img, d) for d in ("h", "v", "d")}


def npcr_uaci(c1, c2):
    """Compare two cipher images. Returns (NPCR %, UACI %).

    NPCR: percentage of values that differ. Ideal for random images: 99.61.
    UACI: average size of the difference / 255. Ideal for random images: 33.46.
    """
    _check_same_shape(c1, c2)
    npcr = np.mean(c1 != c2) * 100
    uaci = np.mean(np.abs(c1.astype(np.float64) - c2.astype(np.float64)) / 255) * 100
    return float(npcr), float(uaci)


def time_ms(fn, *args, repeat=3):
    """Run fn(*args) `repeat` times. Returns (last result, average milliseconds)."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    start = time.perf_counter()
    for _ in range(repeat):
        result = fn(*args)
    elapsed = (time.perf_counter() - start) * 1000 / repeat
    return result, elapsed


# ---------------------------------------------------------------- figures
def _channel_names(img):
    if img.ndim == 2 or img.shape[2] == 1:
        return [("Gray", "black")]
    names = [("R", "red"), ("G", "green"), ("B", "blue"), ("Alpha", "gray")]
    return names[: img.shape[2]]


def _rgb_channels(img):
    """Channels reordered from OpenCV's BGR(A) to RGB(A)."""
    channels = _channels(img)
    if len(channels) >= 3:
        channels[0], channels[2] = channels[2], channels[0]
    return channels


def plot_histograms(orig, enc, dec, path):
    """Histograms of original, encrypted and decrypted (one column per channel)."""
    rows = [("Original", orig), ("Encrypted", enc), ("Decrypted", dec)]
    names = _channel_names(orig)
    if len(names) == 1:  # grayscale: three panels side by side
        fig = Figure(figsize=(13, 3.5), layout="constrained")
        axes = fig.subplots(1, 3)
        grid = [[ax] for ax in axes]
    else:                # colour: one row per image, one column per channel
        fig = Figure(figsize=(3.8 * len(names), 8), layout="constrained")
        grid = fig.subplots(3, len(names))

    for row_axes, (title, img) in zip(grid, rows):
        for ax, channel, (name, color) in zip(row_axes, _rgb_channels(img), names):
            counts = np.bincount(channel.reshape(-1), minlength=256)
            ax.bar(np.arange(256), counts, width=1.0, color=color)
            ax.set_title(f"{title} - {name}")
            ax.set_xlim(0, 255)
            ax.set_xlabel("pixel value")
            ax.set_ylabel("count")
    fig.savefig(path, dpi=120)


def _show(ax, img, title):
    """Draw a uint8 image exactly as it is (no contrast stretching)."""
    if img.ndim == 2 or img.shape[2] == 1:
        ax.imshow(img.reshape(img.shape[:2]), cmap="gray", vmin=0, vmax=255,
                  interpolation="none")
    else:
        ax.imshow(np.dstack(_rgb_channels(img)), interpolation="none")
    ax.set_title(title)
    ax.axis("off")


def make_comparison_figure(orig, scrambled, enc, dec_ok, dec_wrong, path):
    """Five panels showing the whole pipeline."""
    panels = [
        (orig, "Original"),
        (scrambled, "Scrambled"),
        (enc, "Encrypted"),
        (dec_ok, "Decrypted (correct key)"),
        (dec_wrong, "Decrypted (wrong key)"),
    ]
    fig = Figure(figsize=(20, 4.5), layout="constrained")
    for ax, (img, title) in zip(fig.subplots(1, 5), panels):
        _show(ax, img, title)
    fig.savefig(path, dpi=130)


def results_table(rows, csv_path, md_path):
    """Write a list of dicts (same keys) as a CSV file and a Markdown table."""
    if not rows:
        raise ValueError("rows is empty")
    headers = list(rows[0])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
