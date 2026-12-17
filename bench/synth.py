"""Make synthetic test clips with a known answer.

Each clip shows a pen writing a known text. The page, the tip and the lower half of the pen are
hidden behind a barrier, as in the viral demo. The clip carries a simulated pen-scratch soundtrack.
Because the text and the true tip path are known, the reader can be scored.

This is a simulation: a drawn pen, a rigid lever, a noise-burst "scratch". It tests the tracking,
the geometry and the reading. It does not prove anything about a real phone clip.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave

import cv2
import numpy as np
from HersheyFonts import HersheyFonts

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pen_reader.reconstruct import smooth  # noqa: E402
from pen_reader.sound import ffmpeg_exe  # noqa: E402

W, H, FPS, RATE, SHIFT = 960, 540, 30, 16000, 4
STYLES = {"print": "futural", "script": "scripts"}


def text_strokes(text: str, style: str) -> list[np.ndarray]:
    font = HersheyFonts()
    font.load_default_font(STYLES[style])
    font.normalize_rendering(100)
    out = []
    for stroke in font.strokes_for_text(text):
        pts = np.array(stroke, dtype=float)
        if len(pts) >= 2:
            pts[:, 1] = -pts[:, 1]  # Hershey is y-up; images are y-down
            out.append(pts)
    return out


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    if dist[-1] < 1e-6:
        return pts[:1].repeat(2, axis=0)
    n = max(2, int(np.ceil(dist[-1] / step)) + 1)
    at = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(at, dist, pts[:, k]) for k in range(2)], axis=1)


def timeline(text: str, style: str, rng: np.random.Generator):
    """The tip's position and pen-down flag for every video frame."""
    size = rng.uniform(34, 46)  # letter height on screen, px
    speed = rng.uniform(4.5, 6.5)  # tip travel per frame, px
    squash = rng.uniform(0.6, 1.0)  # low camera angle flattens the page
    slant = rng.uniform(-0.25, 0.05)
    tilt = np.deg2rad(rng.uniform(-3, 3))
    rot = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])

    strokes = []
    for pts in text_strokes(text, style):
        pts = pts * (size / 100.0)
        pts[:, 0] += slant * pts[:, 1]
        pts = _resample(pts, 2.0)
        wobble = smooth(rng.normal(0, 1.0, pts.shape), 6.0) * size * 0.05
        pts = (pts + wobble) @ rot.T
        pts[:, 1] *= squash
        strokes.append(_resample(pts, speed))

    everything = np.concatenate(strokes)
    centre = (everything.min(axis=0) + everything.max(axis=0)) / 2
    shift = np.array([W / 2, 425.0]) - centre
    strokes = [s + shift for s in strokes]

    tip, down = [], []
    idle = 12
    tip += [strokes[0][0]] * idle
    down += [False] * idle
    for i, stroke in enumerate(strokes):
        tip += list(stroke)
        down += [True] * len(stroke)
        if i + 1 < len(strokes):
            a, b = stroke[-1], strokes[i + 1][0]
            n = max(3, int(np.linalg.norm(b - a) / (1.6 * speed)))
            for t in np.linspace(0, 1, n + 2)[1:-1]:
                lift = np.array([0.0, -5.0 * np.sin(np.pi * t)])
                tip.append(a + (b - a) * t + lift)
                down.append(False)
    tip += [strokes[-1][-1]] * idle
    down += [False] * idle
    return np.array(tip), np.array(down), {"size": size, "speed": speed, "squash": squash}


def _line(img, a, b, colour, thickness):
    pa = tuple(int(round(v * (1 << SHIFT))) for v in a)
    pb = tuple(int(round(v * (1 << SHIFT))) for v in b)
    cv2.line(img, pa, pb, colour, thickness, cv2.LINE_AA, SHIFT)


def _scratch_audio(down: np.ndarray, speed: np.ndarray, rng: np.random.Generator):
    n = int(len(down) * RATE / FPS)
    t_frames = (np.arange(len(down)) + 0.5) / FPS
    t = np.arange(n) / RATE
    level = np.interp(t, t_frames, down * (0.4 + 0.6 * np.clip(speed / (speed[down].mean() + 1e-9), 0, 2)))
    scratch = np.diff(rng.normal(0, 1, n + 1)) * level * 0.05
    snr_db = rng.uniform(0, 15)
    room = rng.normal(0, 1, n) * 0.07 / (10 ** (snr_db / 20))
    hum = 0.01 * np.sin(2 * np.pi * 120 * t)
    audio = scratch + room + hum
    for _ in range(3):  # unrelated knocks, so loudness alone is not a clean signal
        at = rng.integers(0, max(1, n - 400))
        audio[at : at + 320] += rng.normal(0, 0.12, 320) * np.hanning(320)
    return np.clip(audio, -1, 1), snr_db


def make_clip(text: str, style: str, seed: int, out_dir: str, name: str) -> dict:
    rng = np.random.default_rng(seed)
    tip, down, info = timeline(text, style, rng)
    n = len(tip)

    pen_len = rng.uniform(300, 360)
    band_frac = rng.uniform(0.35, 0.5)  # where the visible mark sits, as a fraction from the top
    offset = np.array([rng.uniform(30, 80), -rng.uniform(100, 130)])
    grip = smooth(tip, 0.5 * FPS) + offset + smooth(rng.normal(0, 1.2, tip.shape), 4.0)
    axis = grip - tip
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    top = tip + pen_len * axis
    low = top + band_frac * (tip - top)
    hand = tip + 0.28 * pen_len * axis
    barrier_y = int(tip[:, 1].min() - 45)

    shake = np.clip(np.cumsum(rng.normal(0, 0.12, (n, 2)), axis=0), -1.2, 1.2)
    front = bool(rng.integers(0, 2))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wall = 165 + 18 * (yy / H) + cv2.GaussianBlur(rng.normal(0, 60, (H, W)).astype(np.float32), (0, 0), 14)
    background = np.stack([wall * 0.95, wall, wall * 1.03], axis=2)
    barrier_tex = 52 + cv2.GaussianBlur(rng.normal(0, 40, (H, W)).astype(np.float32), (0, 0), 9)

    os.makedirs(out_dir, exist_ok=True)
    silent = os.path.join(out_dir, name + ".silent.mp4")
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        frame = background.copy()
        _line(frame, tip[i], top[i], (140, 62, 30), 10)
        _line(frame, top[i], top[i] + 0.14 * (tip[i] - top[i]), (205, 203, 200), 11)
        ring = axis[i] * 3.5
        _line(frame, low[i] - ring, low[i] + ring, (40, 215, 240), 11)
        cv2.ellipse(frame, tuple(int(round(v * (1 << SHIFT))) for v in hand[i]),
                    (58 << SHIFT, 44 << SHIFT), 20, 0, 360, (150, 178, 224), -1, cv2.LINE_AA, SHIFT)
        frame[barrier_y:] = np.stack([barrier_tex[barrier_y:]] * 3, axis=2) * (0.9, 1.0, 1.05)
        move = np.float32([[1, 0, shake[i, 0]], [0, 1, shake[i, 1]]])
        frame = cv2.warpAffine(frame, move, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame = frame * rng.uniform(0.99, 1.01) + rng.normal(0, 2.5, frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if front:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        writer.write(frame)
    writer.release()

    speed = np.concatenate([[0.0], np.linalg.norm(np.diff(tip, axis=0), axis=1)])
    audio, snr_db = _scratch_audio(down, speed, rng)
    wav = os.path.join(out_dir, name + ".wav")
    with wave.open(wav, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((audio * 32767).astype(np.int16).tobytes())
    video = os.path.join(out_dir, name + ".mp4")
    subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                    "-shortest", video], check=True)
    os.remove(silent)
    os.remove(wav)

    def seen(points):  # where a point lands in the finished video
        p = points + shake
        return np.array([W - 1, H - 1]) - p if front else p

    truth = {
        "name": name, "text": text, "style": style, "seed": seed, "fps": FPS, "front": front,
        "ratio": (1 - band_frac) / band_frac, "sound_snr_db": float(snr_db), **info,
        "top": seen(top).tolist(), "low": seen(low).tolist(), "tip": seen(tip).tolist(), "down": down.tolist(),
    }
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(truth, f)
    return truth


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "clips")
    t = make_clip("hello world", "print", 1, out, "sample")
    print(f"wrote {os.path.join(out, 'sample.mp4')}: {len(t['tip'])} frames, front={t['front']}")
