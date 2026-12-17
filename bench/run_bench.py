"""The scoreboard: how often does the reading match what was actually written?

    python bench/run_bench.py                 # 40 clips, four conditions, writes SCOREBOARD.md
    python bench/run_bench.py --n 10          # a quick pass
    python bench/run_bench.py --no-read       # make clips and path pictures only, no model calls

Four conditions per clip, and only one thing changes between neighbours:
  ceiling       the true tip path and true pen lifts: what a perfect tracker would hand the reader
  motion+sound  the full pipeline: tracked pen, lever geometry, pen lifts from the sound
  motion only   the same, with the sound ignored (the path is one unbroken line)
  no geometry   the same as motion+sound, but the raw path of the pen top is drawn, with no
                lever geometry: what the camera literally sees. This is the control.

Model replies are cached in results.json, so a re-run costs nothing for clips already read.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import synth  # noqa: E402
from pen_reader import analyse, reader, reconstruct, render  # noqa: E402

PHRASES = [
    "hello world", "Meet at noon", "buy milk", "Thank you", "call me later", "Top Secret", "blue sky",
    "see you soon", "pay the rent", "Good morning", "open the door", "Happy Birthday", "left turn",
    "not today", "pizza night", "Dear John", "trust me", "be right back", "lucky day", "Nice try",
    "gate 17", "room 42", "table 9", "at 5 pm", "the answer", "winter", "coffee", "Sunday", "robot", "yes",
]
CONDITIONS = ["ceiling", "motion+sound", "motion only", "no geometry"]


def make_codes(count: int) -> list[str]:
    """Strings with no meaning, so the reader cannot lean on knowing English."""
    rng = np.random.default_rng(2026)
    letters = "abcdefghijkmnopqrstuvwxyz"
    return ["".join(rng.choice(list(letters), 3)) + " " + "".join(rng.choice(list("0123456789"), 3))
            for _ in range(count)]


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def char_accuracy(truth: str, got: str) -> float:
    a, b = norm(truth), norm(got)
    return 1.0 - edit_distance(a, b) / max(len(a), len(b), 1)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sheets_for(truth: dict, video: str) -> tuple[dict, dict]:
    """The four path pictures for one clip, and the instrument's own error against the truth."""
    rng = np.random.default_rng(truth["seed"] + 77)
    top, low, tip, down = (np.array(truth[k]) for k in ("top", "low", "tip", "down"))
    clicks = [tuple(top[0] + rng.uniform(-2, 2, 2)), tuple(low[0] + rng.uniform(-2, 2, 2))]
    ratio_guess = truth["ratio"] * math.exp(rng.uniform(-0.2, 0.2))  # a person's estimate, not the true value

    full = analyse(video, clicks, ratio=ratio_guess)
    silent = analyse(video, clicks, ratio=ratio_guess, use_sound=False)
    n = min(len(tip), len(full["tip"]))
    raw_top = reconstruct.orient(reconstruct.smooth(full["tracks"][0], 0.8))
    true_path = reconstruct.orient(tip)

    sheets = {
        "ceiling": render.reader_sheet(reconstruct.strokes(true_path, down), True),
        "motion+sound": full["sheet"],
        "motion only": silent["sheet"],
        "no geometry": render.reader_sheet(reconstruct.strokes(raw_top, full["pen_down"]), True),
    }
    err = full["tip"][:n] - tip[:n]
    err -= err.mean(axis=0)
    stats = {
        "track_err_px": float(np.linalg.norm(full["tracks"][0][:n] - top[:n], axis=1).mean()),
        "tip_err_px": float(np.linalg.norm(err, axis=1).mean()),
        "tip_err_frac_of_letter": float(np.linalg.norm(err, axis=1).mean() / truth["size"]),
        "sound_used": full["pen_down"] is not None,
        "sound_agreement": float((full["pen_down"][:n] == down[:n]).mean()) if full["pen_down"] is not None else None,
    }
    return sheets, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="clips (three in four are phrases, one in four meaningless codes)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--model", default=reader.DEFAULT_MODEL)
    ap.add_argument("--no-read", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    n_codes = args.n // 4
    texts = [(t, "phrase") for t in PHRASES[: args.n - n_codes]] + [(t, "code") for t in make_codes(n_codes)]
    clips_dir, sheets_dir = os.path.join(args.out, "clips"), os.path.join(args.out, "sheets")
    os.makedirs(sheets_dir, exist_ok=True)
    results_path = os.path.join(args.out, "results.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}

    jobs = []
    for i, (text, kind) in enumerate(texts):
        name = f"clip_{i:03d}"
        style = "print" if i % 2 == 0 else "script"
        truth_path = os.path.join(clips_dir, name + ".json")
        if os.path.exists(truth_path):
            truth = json.load(open(truth_path))
        else:
            truth = synth.make_clip(text, style, 1000 + i, clips_dir, name)
        entry = results.setdefault(name, {"text": text, "kind": kind, "style": style, "front": truth["front"], "reads": {}})
        if "stats" not in entry or any(not os.path.exists(os.path.join(sheets_dir, f"{name}_{c.replace(' ', '_')}.png"))
                                       for c in CONDITIONS):
            sheets, entry["stats"] = sheets_for(truth, os.path.join(clips_dir, name + ".mp4"))
            for cond, sheet in sheets.items():
                cv2.imwrite(os.path.join(sheets_dir, f"{name}_{cond.replace(' ', '_')}.png"), sheet)
        for cond in CONDITIONS:
            if cond not in entry["reads"]:
                jobs.append((name, cond))
        print(f"{name}  {style:6s} {kind:6s} tip error {entry['stats']['tip_err_px']:.1f}px  {text}")
    json.dump(results, open(results_path, "w"), indent=1)

    if not args.no_read and jobs:
        print(f"\nreading {len(jobs)} path pictures with {args.model} ...")

        def read(job):
            name, cond = job
            sheet = cv2.imread(os.path.join(sheets_dir, f"{name}_{cond.replace(' ', '_')}.png"))
            text, panel = reader.read_trace(sheet, True, model=args.model)
            return name, cond, text, panel

        with ThreadPoolExecutor(args.workers) as pool:
            for name, cond, text, panel in pool.map(read, jobs):
                results[name]["reads"][cond] = {"text": text, "panel": panel, "model": args.model}
                json.dump(results, open(results_path, "w"), indent=1)

    write_scoreboard(results, args)
    return 0


def write_scoreboard(results: dict, args) -> None:
    done = {k: v for k, v in results.items() if all(c in v["reads"] for c in CONDITIONS)}
    if not done:
        print("no clips have been read yet; no scoreboard written")
        return

    def row(label: str, entries: list[dict], cond: str) -> str:
        n = len(entries)
        hits = sum(norm(e["reads"][cond]["text"]) == norm(e["text"]) for e in entries)
        lo, hi = wilson(hits, n)
        chars = np.mean([char_accuracy(e["text"], e["reads"][cond]["text"]) for e in entries])
        return f"| {label} | {hits} of {n} | {100 * hits / n:.0f}% | {100 * lo:.0f}% to {100 * hi:.0f}% | {100 * chars:.0f}% |"

    entries = list(done.values())
    head = "| | Read exactly right | Rate | 95% interval | Characters right |\n|---|---|---|---|---|"
    lines = [
        "# Scoreboard",
        "",
        f"Measured {datetime.date.today().isoformat()} · reader: {'a Claude model' if args.model.startswith('claude') else 'a vision model'} · {len(entries)} synthetic clips · "
        f"pen-reader {__import__('pen_reader').__version__}",
        "",
        "**These are synthetic clips**: a drawn pen, a simulated scratch sound, a known text. They test the",
        "tracking, the geometry and the reading. They say nothing yet about a real phone clip.",
        "",
        "A reading counts as right only if every letter, digit and space matches (case and punctuation ignored).",
        "",
        "## All clips",
        "",
        head,
    ]
    lines += [row(f"**{c}**", entries, c) for c in CONDITIONS]
    for title, key, values in (("Real phrases against meaningless codes", "kind", ("phrase", "code")),
                               ("Print against script", "style", ("print", "script"))):
        lines += ["", f"## {title}", "", head]
        for value in values:
            subset = [e for e in entries if e[key] == value]
            lines += [row(f"{value} · {c}", subset, c) for c in CONDITIONS if subset]
    def right(e, cond):
        return norm(e["reads"][cond]["text"]) == norm(e["text"])

    def digits(text):
        return re.sub(r"[^0-9]", "", text)

    codes = [e for e in entries if e["kind"] == "code"]
    with_sound = sum(right(e, "motion+sound") and not right(e, "motion only") for e in entries)
    without = sum(right(e, "motion only") and not right(e, "motion+sound") for e in entries)
    lines += [
        "",
        "## What the sound adds, clip by clip",
        "",
        f"{with_sound} clips were read right only with the sound; {without} only without it. "
        "The same clips, the same tracking: the pen lifts are the only difference.",
    ]
    if codes:
        lines += [
            "",
            "## Digits alone, in the code clips",
            "",
            "The codes are three letters and three digits. Counting only whether the three digits came out right:",
            "",
            "| | Digits right |",
            "|---|---|",
        ] + [f"| {c} | {sum(digits(e['reads'][c]['text']) == digits(e['text']) for e in codes)} of {len(codes)} |"
             for c in CONDITIONS]
    stats = [e["stats"] for e in entries]
    agree = [s["sound_agreement"] for s in stats if s["sound_agreement"] is not None]
    lines += [
        "",
        "## The instrument itself",
        "",
        f"- Pen-top position error: {np.mean([s['track_err_px'] for s in stats]):.2f} px on average, "
        "which includes a starting click placed up to 2 px off on purpose.",
        f"- Hidden-tip error after reconstruction: {np.mean([s['tip_err_px'] for s in stats]):.2f} px on average, "
        f"{100 * np.mean([s['tip_err_frac_of_letter'] for s in stats]):.0f}% of a letter's height.",
        f"- Sound was usable in {sum(s['sound_used'] for s in stats)} of {len(stats)} clips"
        + (f"; where used, it agreed with the true pen-down frames {100 * np.mean(agree):.0f}% of the time." if agree else "."),
        "",
        "## Every reading",
        "",
        "| Clip | Written | " + " | ".join(CONDITIONS) + " |",
        "|---|---|" + "---|" * len(CONDITIONS),
    ]
    for name, e in sorted(done.items()):
        cells = [("**" + e["reads"][c]["text"] + "**") if norm(e["reads"][c]["text"]) == norm(e["text"])
                 else (e["reads"][c]["text"] or "(declined)") for c in CONDITIONS]
        lines.append(f"| {name} | {e['text']} | " + " | ".join(cells) + " |")
    root = os.path.dirname(HERE)
    path = os.path.join(root, "SCOREBOARD.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nscoreboard written: {path}")

    # The README shows the headline table. It is written from here so the two cannot disagree.
    readme = os.path.join(root, "README.md")
    start, end = "<!-- scoreboard:start -->", "<!-- scoreboard:end -->"
    text = open(readme, encoding="utf-8").read() if os.path.exists(readme) else ""
    if start in text and end in text:
        block = "\n".join([start, lines[2], "", head] + [row(f"**{c}**", entries, c) for c in CONDITIONS] + [end])
        text = text[: text.index(start)] + block + text[text.index(end) + len(end):]
        with open(readme, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print("\n".join(lines[9 : 13 + len(CONDITIONS)]))


if __name__ == "__main__":
    sys.exit(main())
