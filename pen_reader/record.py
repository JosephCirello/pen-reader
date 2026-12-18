"""Record a clip from a webcam, with its microphone: python -m pen_reader.record clip.mp4

Three beeps, then it records. One long beep when it stops. Windows only for now
(it uses DirectShow through ffmpeg).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

from .sound import ffmpeg_exe


def devices() -> tuple[list[str], list[str]]:
    """The cameras and microphones Windows offers, by name, in its own order."""
    out = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stderr
    cams = re.findall(r'"([^"]+)" \(video\)', out)
    mics = re.findall(r'"([^"]+)" \(audio\)', out)
    return cams, mics


def _beep(freq: int, ms: int) -> None:
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        time.sleep(ms / 1000)


def still(camera: str, out_path: str, size: str = "1280x720") -> None:
    """One picture, to check where the camera is pointing."""
    subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "dshow", "-vcodec", "mjpeg",
         "-video_size", size, "-framerate", "30", "-i", f"video={camera}",
         "-ss", "1.5", "-frames:v", "1", out_path],
        check=True,
    )


def record(out_path: str, seconds: float, camera: str, mic: str | None,
           size: str = "1280x720", countdown: bool = True) -> None:
    source = f"video={camera}" + (f":audio={mic}" if mic else "")
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "dshow", "-rtbufsize", "512M", "-vcodec", "mjpeg",
           "-video_size", size, "-framerate", "30", "-i", source,
           "-t", f"{seconds:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-r", "30"]
    if mic:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd.append(out_path)
    if countdown:
        for _ in range(3):
            _beep(880, 180)
            time.sleep(0.8)
    subprocess.run(cmd, check=True)
    if countdown:
        _beep(440, 600)


def check(camera: str, size: str = "1280x720", seconds: float = 4.0) -> tuple[float, float]:
    """How many real pictures a second the camera delivers right now, and how bright they are.

    In dim light a webcam repeats pictures: the file says 30 a second, the camera gives 10.
    """
    import os
    import tempfile

    import cv2
    import numpy as np

    path = os.path.join(tempfile.mkdtemp(prefix="pen_reader_"), "check.mp4")
    record(path, seconds, camera, None, size, countdown=False)
    cap = cv2.VideoCapture(path)
    prev, real, total, brightness = None, 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25).astype(np.float32)
        total += 1
        brightness += float(gray.mean())
        if prev is None or float(np.abs(gray - prev).mean()) > 0.05:
            real += 1
        prev = gray
    cap.release()
    try:
        os.remove(path)
    except OSError:
        pass
    return real / seconds, brightness / max(1, total)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pen_reader.record", description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", help="where to save the clip, for example clip.mp4")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--camera", help="camera name (default: the last one Windows lists)")
    ap.add_argument("--mic", help='microphone name (default: the one that matches the camera, else the first). "none" for no sound')
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--list", action="store_true", help="show the cameras and microphones, then stop")
    ap.add_argument("--still", action="store_true", help="save one picture instead of a clip, to check the framing")
    ap.add_argument("--check", action="store_true",
                    help="measure how many real pictures a second the camera gives in this light, then stop")
    args = ap.parse_args(argv)

    cams, mics = devices()
    if args.check:
        if not cams:
            print("no camera found", file=sys.stderr)
            return 1
        camera = args.camera or cams[-1]
        rate, brightness = check(camera, args.size)
        print(f"camera     : {camera}")
        print(f"real speed : {rate:.0f} pictures a second (30 is the goal; below 20, add light)")
        print(f"brightness : {brightness:.0f} of 255")
        return 0
    if args.list or not args.out:
        print("cameras     :", ", ".join(cams) or "(none found)")
        print("microphones :", ", ".join(mics) or "(none found)")
        return 0
    if not cams:
        print("no camera found", file=sys.stderr)
        return 1
    camera = args.camera or cams[-1]
    if args.mic == "none":
        mic = None
    elif args.mic:
        mic = args.mic
    else:
        key = camera.lower().split()[0]
        mic = next((m for m in mics if key in m.lower()), mics[0] if mics else None)

    if args.still:
        still(camera, args.out, args.size)
        print(f"picture saved : {args.out}")
        return 0
    print(f"camera : {camera}")
    print(f"sound  : {mic or '(none)'}")
    print(f"three beeps, then {args.seconds:.0f} seconds of recording, then one long beep")
    record(args.out, args.seconds, camera, mic, args.size)
    print(f"clip saved : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
