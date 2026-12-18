"""Draw the reconstructed pen path, and the side-by-side demo video."""
from __future__ import annotations

import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sound import ffmpeg_exe

INK = (45, 35, 30)
PAPER = (255, 255, 255)
SHIFT = 4


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text(img: np.ndarray, text: str, xy, size: int, colour) -> None:
    pil = Image.fromarray(img)
    ImageDraw.Draw(pil).text(xy, text, font=_font(size), fill=tuple(int(c) for c in colour))
    img[:] = np.asarray(pil)


def _fit(points: np.ndarray, width: int, height: int, pad: int):
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    scale = min((width - 2 * pad) / span[0], (height - 2 * pad) / span[1])
    offset = np.array([width, height]) / 2 - scale * (lo + hi) / 2
    return scale, offset


def _polyline(img: np.ndarray, pts: np.ndarray, colour, thickness: int) -> None:
    fixed = np.round(pts * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [fixed], False, colour, thickness, cv2.LINE_AA, SHIFT)


def draw_trace(stroke_list, width: int = 1400, pad: int = 50, thickness: int = 4) -> np.ndarray:
    """The strokes as dark ink on a white page, scaled to fit `width`."""
    points = np.concatenate(stroke_list)
    span = np.maximum(points.max(axis=0) - points.min(axis=0), 1e-6)
    height = int(np.clip((width - 2 * pad) * span[1] / span[0] + 2 * pad, 240, 760))
    scale, offset = _fit(points, width, height, pad)
    page = np.full((height, width, 3), PAPER, np.uint8)
    for stroke in stroke_list:
        _polyline(page, stroke * scale + offset, INK, thickness)
    return page


def reader_sheet(stroke_list, both_ways: bool) -> np.ndarray:
    """What the reading model is shown. With `both_ways`, the path and its upside-down twin."""
    if not both_ways:
        return draw_trace(stroke_list)
    panels = []
    for label, flipped in (("A", stroke_list), ("B", [-s for s in stroke_list])):
        page = draw_trace(flipped)
        cv2.rectangle(page, (0, 0), (page.shape[1] - 1, page.shape[0] - 1), (190, 190, 190), 2)
        _text(page, f"Panel {label}", (14, 8), 28, (150, 150, 150))
        panels.append(page)
    return np.vstack(panels)


def demo_video(video_path: str, out_path: str, tracks: np.ndarray, tip: np.ndarray, pen_down, text: str | None,
               camera_label: str = "Camera: pen top only") -> None:
    """Source video with the tracked points, the path as it is drawn, then the reading."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H, half = 1280, 720, 640
    bg, panel, teal, orange, grey = (24, 18, 14), (38, 30, 24), (200, 200, 60), (40, 150, 255), (170, 160, 150)
    trace_box, text_box = (half + 20, 70, W - 20, 400), (half + 20, 470, W - 20, H - 20)
    tw, th = trace_box[2] - trace_box[0], trace_box[3] - trace_box[1]
    scale, offset = _fit(tip, tw, th, 24)
    canvas_pts = tip * scale + offset + np.array(trace_box[:2])

    raw_path = out_path + ".raw.mp4"
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    trace_layer = np.zeros((H, W, 3), np.uint8)
    n = len(tip)
    frame_out = None
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]
        k = min(half / fw, (H - 60) / fh)
        small = cv2.resize(frame, (int(fw * k), int(fh * k)), interpolation=cv2.INTER_AREA)
        ox, oy = (half - small.shape[1]) // 2, 50 + (H - 60 - small.shape[0]) // 2
        frame_out = np.full((H, W, 3), bg, np.uint8)
        frame_out[oy : oy + small.shape[0], ox : ox + small.shape[1]] = small
        for j, colour in zip(range(len(tracks)), (orange, teal)):
            x, y = tracks[j, i] * k + (ox, oy)
            cv2.circle(frame_out, (int(x), int(y)), 11, colour, 2, cv2.LINE_AA)
            cv2.circle(frame_out, (int(x), int(y)), 3, colour, -1, cv2.LINE_AA)
        cv2.rectangle(frame_out, trace_box[:2], trace_box[2:], panel, -1)
        cv2.rectangle(frame_out, text_box[:2], text_box[2:], panel, -1)
        if i > 0 and (pen_down is None or (pen_down[i] and pen_down[i - 1])):
            _polyline(trace_layer, canvas_pts[i - 1 : i + 1], teal, 3)
        mask = trace_layer.any(axis=2)
        frame_out[mask] = trace_layer[mask]
        cv2.circle(frame_out, tuple(int(v) for v in canvas_pts[i]), 5, orange, -1, cv2.LINE_AA)
        _text(frame_out, camera_label, (20, 14), 22, grey)
        _text(frame_out, "Reconstructed pen tip path", (half + 20, 34), 22, grey)
        _text(frame_out, "Reading", (half + 20, 434), 22, grey)
        _text(frame_out, "analysing...", (text_box[0] + 20, text_box[1] + 22), 26, (110, 104, 98))
        writer.write(frame_out)
    cap.release()
    if frame_out is not None:
        final = frame_out.copy()
        cv2.rectangle(final, text_box[:2], text_box[2:], panel, -1)
        shown = text if text else "(no reader was run)"
        size = int(np.clip(1500 / max(len(shown), 12), 30, 64))
        _text(final, shown, (text_box[0] + 20, text_box[1] + 60), size, (245, 240, 235))
        for _ in range(int(fps * 2.5)):
            writer.write(final)
    writer.release()
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-i", raw_path, "-i", video_path, "-map", "0:v", "-map", "1:a?",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", out_path]
    if subprocess.run(cmd).returncode == 0:
        import os

        os.remove(raw_path)
