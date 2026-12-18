"""Turn the motion of the visible pen into the path of the hidden tip.

A pen is a rigid stick. If two points on it are seen, the tip lies on the same line,
a fixed proportion further along: tip = low + ratio * (low - top). `ratio` is the hidden
length of the pen (lowest visible point to tip) divided by the visible length between
the two tracked points.
"""
from __future__ import annotations

import numpy as np


def smooth(path: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(path) < 3:
        return path.copy()
    radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(path, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(path.shape[1])], axis=1)


def tip_from_two_points(top: np.ndarray, low: np.ndarray, ratio: float) -> np.ndarray:
    return low + ratio * (low - top)


def tip_from_top_only(top: np.ndarray, fps: float, gain: float = 1.0) -> np.ndarray:
    """Fallback when only the top of the pen is visible.

    The slow drift of the top is taken as the hand sliding along the line; the fast part
    is the pen pivoting in the fingers, which the tip mirrors.
    """
    drift = smooth(top, sigma=0.6 * fps)
    return drift - gain * (top - drift)


def orient(path: np.ndarray, view: str = "behind", stretch: float = 1.0) -> np.ndarray:
    """`front` means the camera faces the writer, so the page is seen upside down."""
    out = path - path.mean(axis=0)
    if view == "front":
        out = -out
    out[:, 1] *= stretch
    return out


def level(path: np.ndarray) -> np.ndarray:
    """Turn the path so the line of writing runs flat.

    A camera is rarely square to the page. Writing travels much further along its line
    than up and down, so the direction of greatest spread is taken as the line. Which way
    is up is still unknown; the reader is shown both.
    """
    centred = path - path.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = vt[0] if vt[0][0] >= 0 else -vt[0]
    across = np.array([-along[1], along[0]])
    return np.stack([centred @ along, centred @ across], axis=1)


def strokes(path: np.ndarray, pen_down: np.ndarray | None) -> list[np.ndarray]:
    """Split the path into pen-down strokes. With no pen-down signal it is one stroke."""
    if pen_down is None:
        return [path]
    out, start = [], None
    for i, down in enumerate(pen_down[: len(path)]):
        if down and start is None:
            start = i
        elif not down and start is not None:
            if i - start >= 2:
                out.append(path[start:i])
            start = None
    if start is not None and len(path) - start >= 2:
        out.append(path[start:])
    return out or [path]
