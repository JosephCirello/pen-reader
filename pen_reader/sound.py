"""Pen up or pen down, from the scratch of the pen in the video's own sound."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np


def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def read_audio(video_path: str, rate: int = 16000) -> np.ndarray | None:
    """The video's sound as mono float samples, or None if it has none."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0 or len(done.stdout) < 2 * rate // 10:
        return None
    return np.frombuffer(done.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def scratch_energy(audio: np.ndarray, rate: int, fps: float, n_frames: int, band=(2000.0, 7500.0)) -> np.ndarray:
    """Log energy of the scratch band, one value per video frame."""
    hop = rate / fps
    size = int(2 ** np.ceil(np.log2(hop * 1.5)))
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1.0 / rate)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    out = np.full(n_frames, np.nan)
    for i in range(n_frames):
        centre = int((i + 0.5) * hop)
        start = centre - size // 2
        if start < 0 or start + size > len(audio):
            continue
        spectrum = np.abs(np.fft.rfft(audio[start : start + size] * window)) ** 2
        out[i] = np.log10(spectrum[keep].mean() + 1e-12)
    valid = np.flatnonzero(~np.isnan(out))
    if len(valid) == 0:
        return np.zeros(n_frames)
    return np.interp(np.arange(n_frames), valid, out[valid])  # clip edges take the nearest value


def _otsu(values: np.ndarray) -> tuple[float, float]:
    """Best two-class split of the values, and how far apart the classes are (in sigmas)."""
    hist, edges = np.histogram(values, bins=64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    best, cut = -1.0, centres[len(centres) // 2]
    total = hist.sum()
    for k in range(1, 64):
        w0, w1 = hist[:k].sum(), hist[k:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (hist[:k] * centres[:k]).sum() / w0
        m1 = (hist[k:] * centres[k:]).sum() / w1
        between = w0 * w1 * (m0 - m1) ** 2 / total**2
        if between > best:
            best, cut = between, edges[k]
    low, high = values[values < cut], values[values >= cut]
    if len(low) < 3 or len(high) < 3:
        return float(cut), 0.0
    spread = np.sqrt(0.5 * (low.var() + high.var())) + 1e-9
    return float(cut), float((high.mean() - low.mean()) / spread)


def pen_down_mask(audio: np.ndarray, rate: int, fps: float, n_frames: int, min_separation: float = 2.0):
    """Which frames have the pen on the paper. Returns (mask or None, separation).

    None means the sound does not split cleanly into scratch and silence, so it should
    not be trusted; the caller then draws the path as one continuous line.
    """
    energy = scratch_energy(audio, rate, fps, n_frames)
    cut, separation = _otsu(energy)
    if separation < min_separation:
        return None, separation
    mask = energy >= cut
    padded = np.pad(mask, 1, mode="edge")
    mask = (padded[:-2].astype(int) + padded[1:-1] + padded[2:]) >= 2  # 3-frame majority vote
    return mask, separation
