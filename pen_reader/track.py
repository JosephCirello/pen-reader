"""Follow points on the visible part of a pen through a video, to sub-pixel accuracy."""
from __future__ import annotations

import cv2
import numpy as np


def _subpixel(left: float, centre: float, right: float) -> float:
    denom = left - 2.0 * centre + right
    if abs(denom) < 1e-9:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))


class PatchTracker:
    """Normalised cross-correlation of a small patch, searched near its last position."""

    def __init__(self, gray: np.ndarray, xy, half: int = 12, search: int = 26, adapt: float = 0.03):
        self.half, self.search, self.adapt = half, search, adapt
        self.pos = np.array(xy, dtype=np.float64)
        self.template = self._cut(gray, self.pos)
        self.score = 1.0

    def _cut(self, gray: np.ndarray, pos) -> np.ndarray:
        side = 2 * self.half + 1
        return cv2.getRectSubPix(gray, (side, side), (float(pos[0]), float(pos[1]))).astype(np.float32)

    def update(self, gray: np.ndarray) -> np.ndarray:
        s = self.search
        side = 2 * (self.half + s) + 1
        cx, cy = int(round(self.pos[0])), int(round(self.pos[1]))
        window = cv2.getRectSubPix(gray, (side, side), (float(cx), float(cy))).astype(np.float32)
        result = cv2.matchTemplate(window, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (px, py) = cv2.minMaxLoc(result)
        self.score = float(score)
        if score < 0.25:
            return self.pos.copy()  # lost for this frame: hold position rather than jump
        dx = dy = 0.0
        if 0 < px < result.shape[1] - 1:
            dx = _subpixel(result[py, px - 1], result[py, px], result[py, px + 1])
        if 0 < py < result.shape[0] - 1:
            dy = _subpixel(result[py - 1, px], result[py, px], result[py + 1, px])
        self.pos = np.array([cx + px + dx - s, cy + py + dy - s], dtype=np.float64)
        if score > 0.6 and self.adapt > 0:
            self.template = (1 - self.adapt) * self.template + self.adapt * self._cut(gray, self.pos)
        return self.pos.copy()


def _prepare(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.GaussianBlur(gray, (0, 0), 1.0)


def first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read a frame from {video_path}")
    return frame


def pick_points(frame: np.ndarray, labels=("the TOP END of the pen", "the LOWEST part of the pen you can see")):
    """Ask the user to click the points to follow. Returns a list of (x, y)."""
    points: list[tuple[int, int]] = []
    scale = min(1.0, 1100 / frame.shape[1])
    shown = cv2.resize(frame, None, fx=scale, fy=scale)
    title = "pen-reader: click, then press any key"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(labels):
            points.append((int(x / scale), int(y / scale)))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        view = shown.copy()
        prompt = f"Click {labels[len(points)]}" if len(points) < len(labels) else "Press any key to start"
        cv2.putText(view, prompt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, prompt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(points):
            cv2.circle(view, (int(x * scale), int(y * scale)), 8, (0, 165, 255) if i == 0 else (200, 200, 0), 2)
        cv2.imshow(title, view)
        key = cv2.waitKey(30)
        if key != -1 and len(points) == len(labels):
            break
        if key == 27:
            raise SystemExit("cancelled")
    cv2.destroyWindow(title)
    return points


def track_video(video_path: str, points, half: int = 12, search: int = 26) -> dict:
    """Follow each starting point through the whole video.

    Returns fps, frame size, tracks[point, frame, xy] and scores[point, frame].
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"could not read a frame from {video_path}")
    height, width = frame.shape[:2]
    gray = _prepare(frame)
    trackers = [PatchTracker(gray, p, half=half, search=search) for p in points]
    tracks = [[t.pos.copy()] for t in trackers]
    scores = [[1.0] for _ in trackers]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = _prepare(frame)
        for i, tracker in enumerate(trackers):
            tracks[i].append(tracker.update(gray))
            scores[i].append(tracker.score)
    cap.release()
    return {
        "fps": float(fps),
        "size": (width, height),
        "tracks": np.array(tracks),
        "scores": np.array(scores),
    }
