"""Command line: python -m pen_reader clip.mp4"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

from . import analyse, reader, render, track


def _parse_points(text: str):
    points = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
    if not points or any(len(p) != 2 for p in points):
        raise argparse.ArgumentTypeError('points look like "412,96 430,251"')
    return points


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="pen_reader",
        description="Read handwriting from the motion of the pen, without seeing the page or the tip.",
    )
    ap.add_argument("video", help="a clip of someone writing, with the top of the pen in view")
    ap.add_argument("--points", type=_parse_points,
                    help='pixel positions in the first frame: "topx,topy lowx,lowy". Omit to click them.')
    ap.add_argument("--ratio", type=float, default=0.35,
                    help="hidden pen length / visible length between the two points (default 0.35)")
    ap.add_argument("--view", choices=("auto", "behind", "front"), default="auto",
                    help="where the camera is. auto shows the reader both ways up (default)")
    ap.add_argument("--stretch", type=float, default=1.0, help="stretch the path vertically, for low camera angles")
    ap.add_argument("--tracker", choices=("patch", "rigid"), default="patch",
                    help="patch follows each point alone; rigid follows the whole pen as one stick (real video)")
    ap.add_argument("--no-sound", action="store_true", help="ignore the audio; draw the path as one line")
    ap.add_argument("--no-read", action="store_true", help="stop at the picture of the path; no model call")
    ap.add_argument("--model", default=reader.DEFAULT_MODEL)
    ap.add_argument("--demo", action="store_true", help="also write the side-by-side demo video")
    ap.add_argument("--out", default=None, help="output folder (default: next to the video)")
    args = ap.parse_args(argv)

    if not os.path.exists(args.video):
        ap.error(f"no such file: {args.video}")
    points = args.points or track.pick_points(track.first_frame(args.video))
    result = analyse(args.video, points, ratio=args.ratio, view=args.view, stretch=args.stretch,
                     use_sound=not args.no_sound, tracker=args.tracker)

    out_dir = args.out or os.path.dirname(os.path.abspath(args.video))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(args.video))[0])
    cv2.imwrite(stem + "_trace.png", result["sheet"])
    print(f"points followed : {' '.join(f'{x:.0f},{y:.0f}' for x, y in points)}")
    print(f"tracking quality: {result['scores'].mean():.2f} (1.00 is perfect; below 0.5, pick clearer points)")
    if result["real_fps"] < 0.8 * result["fps"]:
        print(f"camera          : only {result['real_fps']:.0f} real pictures a second "
              f"(the file says {result['fps']:.0f}). Add light; fast strokes are being missed.")
    if args.no_sound:
        print("sound           : ignored")
    elif result["pen_down"] is None:
        print("sound           : no clear pen scratch found, path drawn as one line")
    else:
        print(f"sound           : pen-down found in {int(result['pen_down'].sum())} of {len(result['tip'])} frames")
    print(f"path picture    : {stem}_trace.png")

    text, path = None, result["path"]
    if not args.no_read:
        text, panel = reader.read_trace(result["sheet"], result["both_ways"], model=args.model)
        print(f"reading         : {text or '(the model declined)'}")
        if panel == "B":
            path = -path  # the reader found the writing in the upside-down panel
    if args.demo:
        label = "Camera: only the two marked spots are used" if args.tracker == "rigid" else "Camera: pen top only"
        render.demo_video(args.video, stem + "_demo.mp4", result["tracks"], path, result["pen_down"], text, label)
        print(f"demo video      : {stem}_demo.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
