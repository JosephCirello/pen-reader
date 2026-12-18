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


def _curve_through(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """A smooth curve (Catmull-Rom) through values[k] at times[k], sampled at `at`."""
    if len(times) < 3:
        return np.stack([np.interp(at, times, values[:, d]) for d in range(values.shape[1])], axis=1)
    k = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[k], times[k + 1]
    u = np.clip((at - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)[:, None]
    p1, p2 = values[k], values[k + 1]
    p0 = values[np.maximum(k - 1, 0)]
    p3 = values[np.minimum(k + 2, len(times) - 1)]
    # slopes from the neighbours either side, scaled for uneven gaps in time
    gap = (t1 - t0)[:, None]
    m1 = (p2 - p0) / np.maximum(times[k + 1] - times[np.maximum(k - 1, 0)], 1e-9)[:, None] * gap
    m2 = (p3 - p1) / np.maximum(times[np.minimum(k + 2, len(times) - 1)] - times[k], 1e-9)[:, None] * gap
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2


def _pen_features(gray: np.ndarray, top, low, count: int = 120) -> np.ndarray:
    """Corners to follow, taken only from a thin capsule around the visible pen."""
    top, low = np.asarray(top, np.float64), np.asarray(low, np.float64)
    length = float(np.linalg.norm(low - top))
    mask = np.zeros(gray.shape, np.uint8)
    start = top - 0.06 * (low - top)
    cv2.line(mask, tuple(int(round(v)) for v in start), tuple(int(round(v)) for v in low),
             255, thickness=max(9, int(round(0.2 * length))))
    found = cv2.goodFeaturesToTrack(gray, maxCorners=count, qualityLevel=0.01,
                                    minDistance=max(3, int(length / 40)), mask=mask, blockSize=5)
    return np.empty((0, 1, 2), np.float32) if found is None else found.astype(np.float32)


def _match(gray: np.ndarray, template: np.ndarray, centre, radius: int):
    """Best place for `template` within `radius` of `centre`: (xy, score)."""
    half = template.shape[0] // 2
    h, w = gray.shape
    x0, y0 = int(max(0, centre[0] - radius - half)), int(max(0, centre[1] - radius - half))
    x1, y1 = int(min(w, centre[0] + radius + half + 1)), int(min(h, centre[1] + radius + half + 1))
    if x1 - x0 <= template.shape[1] or y1 - y0 <= template.shape[0]:
        return None, 0.0
    result = cv2.matchTemplate(gray[y0:y1, x0:x1].astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(result)
    return np.array([x0 + px + half, y0 + py + half], np.float64), float(score)


def _find_again(gray: np.ndarray, good_gray: np.ndarray, top, low, scale: float):
    """After losing the pen, find its two points again. None if they are not both found."""
    half = int(round(12 * min(scale, 2.5)))
    side = 2 * half + 1
    cut = lambda p: cv2.getRectSubPix(good_gray, (side, side), (float(p[0]), float(p[1]))).astype(np.float32)
    new_top, s_top = _match(gray, cut(top), top, int(round(170 * scale)))
    if new_top is None or s_top < 0.6:
        return None
    offset = np.asarray(low) - np.asarray(top)
    new_low, s_low = _match(gray, cut(low), new_top + offset, int(round(0.3 * np.linalg.norm(offset))))
    if new_low is None or s_low < 0.5:
        return None
    return new_top, new_low


def track_pen_rigid(video_path: str, points) -> dict:
    """Follow the visible pen as one rigid stick: many small corners, one shared motion.

    For real video, where the hand travels, the pen turns in the fingers, and single
    patches get lost. Each new picture, corners on the pen are followed with optical flow,
    the one move-turn-scale that most of them agree on is found (RANSAC), and the two
    chosen points ride along with it. Returns the same shape as track_video.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"could not read a frame from {video_path}")
    height, width = frame.shape[:2]
    scale = max(1.0, width / 640.0)
    win = int(round(15 * scale)) | 1
    lk = dict(winSize=(win, win), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    gray = _prepare(frame)
    top, low = np.array(points[0], np.float64), np.array(points[1], np.float64)
    feats = _pen_features(gray, top, low)
    tops, lows, scores, real = [top.copy()], [low.copy()], [1.0], [True]
    prev = good_gray = gray
    small_prev = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = _prepare(frame)
        small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        repeated = float(np.abs(small - small_prev).mean()) < 0.05
        small_prev = small
        score, moved = 0.0, False
        if not repeated and len(feats) >= 6:
            nxt, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, feats, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **lk)
            good = (st1.ravel() == 1) & (st2.ravel() == 1) & \
                   (np.linalg.norm((back - feats).reshape(-1, 2), axis=1) < 1.5)
            if good.sum() >= 6:
                src, dst = feats[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
                matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                              ransacReprojThreshold=2.0 * scale)
                if matrix is not None and inliers is not None and inliers.sum() >= 5:
                    top = matrix[:, :2] @ top + matrix[:, 2]
                    low = matrix[:, :2] @ low + matrix[:, 2]
                    keep = inliers.ravel() == 1
                    feats = dst[keep].reshape(-1, 1, 2).astype(np.float32)
                    score = float(keep.sum()) / max(1, len(good))
                    moved = True
        if not repeated:
            if not moved:
                # lost (a fast jump to a new line, or a blurred picture): look for the pen
                # again over a wide area, using how its two points looked when last seen
                found = _find_again(gray, good_gray, top, low, scale)
                if found is not None:
                    top, low = found
                    feats = _pen_features(gray, top, low)
                    score, moved = 0.5, True
            if moved:
                prev = good_gray = gray
                if len(feats) < 40:  # top up with fresh corners on the pen where it is now
                    fresh = _pen_features(gray, top, low)
                    if len(fresh):
                        feats = np.concatenate([feats, fresh])[:160]
        tops.append(top.copy())
        lows.append(low.copy())
        scores.append(score if not repeated else scores[-1])
        real.append(moved)
    cap.release()
    tracks_arr, real_arr = np.array([tops, lows]), np.array(real)
    n = len(real_arr)
    if n > 3 and real_arr.sum() >= 3 and real_arr.mean() < 0.9:
        times = np.flatnonzero(real_arr).astype(np.float64)
        every = np.arange(n, dtype=np.float64)
        tracks_arr = np.stack([_curve_through(times, tr[real_arr], every) for tr in tracks_arr])
    score_arr = np.array(scores)
    return {
        "fps": float(fps),
        "real_fps": float(fps) * float(real_arr.mean()),
        "size": (width, height),
        "tracks": tracks_arr,
        "scores": np.stack([score_arr, score_arr]),
    }


def track_video(video_path: str, points, half: int = 12, search: int = 26) -> dict:
    """Follow each starting point through the whole video.

    Returns fps, frame size, tracks[point, frame, xy], scores[point, frame] and real_fps.

    Webcams in dim light repeat pictures: the file says 30 a second and the camera delivers
    10. Repeated pictures are skipped and the path is drawn as a smooth curve through the
    real ones, so the timing still lines up with the sound.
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
    real = [True]
    small_prev = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = _prepare(frame)
        small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        repeated = float(np.abs(small - small_prev).mean()) < 0.05
        small_prev = small
        real.append(not repeated)
        for i, tracker in enumerate(trackers):
            tracks[i].append(tracker.pos.copy() if repeated else tracker.update(gray))
            scores[i].append(tracker.score)
    cap.release()
    tracks_arr, real_arr = np.array(tracks), np.array(real)
    n = len(real_arr)
    if n > 3 and real_arr.sum() >= 3 and real_arr.mean() < 0.9:
        times = np.flatnonzero(real_arr).astype(np.float64)
        every = np.arange(n, dtype=np.float64)
        tracks_arr = np.stack([_curve_through(times, tr[real_arr], every) for tr in tracks_arr])
    return {
        "fps": float(fps),
        "real_fps": float(fps) * float(real_arr.mean()),
        "size": (width, height),
        "tracks": tracks_arr,
        "scores": np.array(scores),
    }
