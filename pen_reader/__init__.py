"""pen-reader: read handwriting from the motion of the pen, without seeing the page."""
from __future__ import annotations

import numpy as np

from . import reconstruct, render, sound, track

__version__ = "0.1.0"


def analyse(video_path: str, points, ratio: float = 0.35, view: str = "auto", stretch: float = 1.0,
            use_sound: bool = True, smooth_sigma: float = 0.8, tracker: str = "patch") -> dict:
    """Video in, pen-tip path out. `points` is [(x, y) of the pen top, (x, y) lower on the pen].

    tracker: "patch" follows each point on its own (steady clips); "rigid" follows the
    whole visible pen as one stick (real video, where the hand travels and the pen turns).
    """
    if tracker == "rigid" and len(points) >= 2:
        tracked = track.track_pen_rigid(video_path, points)
    else:
        tracked = track.track_video(video_path, points)
    tracks, fps = tracked["tracks"], tracked["fps"]
    if len(points) >= 2:
        tip = reconstruct.tip_from_two_points(tracks[0], tracks[1], ratio)
    else:
        tip = reconstruct.tip_from_top_only(tracks[0], fps)
    tip = reconstruct.smooth(tip, smooth_sigma)

    pen_down, separation = None, 0.0
    if use_sound:
        audio = sound.read_audio(video_path)
        if audio is not None:
            pen_down, separation = sound.pen_down_mask(audio, 16000, fps, len(tip))

    both_ways = view == "auto"
    path = reconstruct.orient(tip, "behind" if both_ways else view, stretch)
    if tracker == "rigid":
        path = reconstruct.level(path)
    stroke_list = reconstruct.strokes(path, pen_down)
    return {
        "fps": fps,
        "real_fps": tracked["real_fps"],
        "tracks": tracks,
        "scores": tracked["scores"],
        "tip": tip,
        "path": path,
        "pen_down": pen_down,
        "sound_separation": separation,
        "strokes": stroke_list,
        "both_ways": both_ways,
        "sheet": render.reader_sheet(stroke_list, both_ways),
    }
