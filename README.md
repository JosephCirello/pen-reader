# pen-reader

**Read what someone wrote by watching the top of their pen. The page and the tip are never seen.**

![The camera sees only the top of the pen. The path of the hidden tip is rebuilt and read.](docs/demo.gif)

*One of the synthetic test clips. Left: what the camera sees. Right: the rebuilt path of the hidden tip, and the model's reading.*

A clip went around this month: a model was shown a video of a hand writing, with the paper out of frame, and it worked out the words from the way the pen moved and the sound of the scratch. This is an open version of that trick you can run on your own clip, with one thing the viral clips leave out: a scoreboard that says how often it is actually right.

## How it works

1. **Follow the pen.** You click two points on the part of the pen you can see: the top end, and the lowest visible spot. The tool follows both through the video to a fraction of a pixel.
2. **Find the hidden tip.** A pen is a rigid stick. If you know where two points on it are, the tip is on the same line, a fixed distance further along. That is school geometry, not AI, and it turns the wobble of the pen top into the path of the tip.
3. **Listen for the scratch.** A pen on paper makes a faint hiss. The tool uses it to tell when the pen is down and when it is lifted, so the path breaks into separate strokes. If the sound is not clean enough to trust, it says so and draws one unbroken line.
4. **Read the path.** The drawn path is handed to a vision model (Claude) with one question: what does this say?

Steps 1 to 3 run on your machine with no model and no key. You get a picture of the reconstructed writing either way.

## Try it

```
pip install -r requirements.txt
python -m pen_reader my_clip.mp4 --demo
```

A window opens on the first frame. Click the top end of the pen, then the lowest part of the pen you can see, then press any key.

You get:

- `my_clip_trace.png`: the reconstructed path of the pen tip
- `my_clip_demo.mp4`: the side-by-side video (camera view, the path being drawn, the reading)
- the reading, printed

The reading step calls the Anthropic API, so it needs `ANTHROPIC_API_KEY` set (or `ant auth login`). Add `--no-read` to skip it and stop at the picture.

### Filming a clip that works

- Keep the camera still. A phone propped against a mug is enough.
- Get the top half of the pen in frame and in focus. Hide the page behind a book if you want the full effect.
- A pen with a clip, a band or a coloured cap tracks better than a plain one.
- Write at a normal size and a normal pace. 60 frames a second gives a smoother path than 30.
- Write on paper on a hard desk if you want the sound to help.

### Options

| Option | What it does |
|---|---|
| `--points "x,y x,y"` | Give the two points as pixel positions instead of clicking |
| `--ratio 0.35` | Hidden length of the pen (lowest visible spot to tip) divided by the visible length between your two points. Change it if the letters come out flattened or exaggerated |
| `--view front` | The camera faces the writer, so the page is seen upside down. The default, `auto`, shows the reader the path both ways up and lets it choose |
| `--stretch 1.5` | Stretch the path vertically, for a low camera angle |
| `--no-sound` | Ignore the audio |
| `--no-read` | No model call |
| `--model` | Which Claude model reads the path |

## Does it actually work?

That is the question most demos skip. `bench/` answers it with clips where the right answer is known.

`bench/synth.py` makes test clips: a drawn pen writes a known text behind a barrier, with a simulated scratch on the soundtrack, camera shake, sensor noise, a low camera angle, and a coin flip for which side the camera is on. `bench/run_bench.py` runs every clip four ways, with one thing changed between neighbours:

| Condition | What the reader is shown |
|---|---|
| **ceiling** | The true tip path and true pen lifts. What a perfect tracker would give |
| **motion+sound** | The full pipeline |
| **motion only** | The same with the sound ignored |
| **no geometry** | The same as motion+sound, but the raw path of the pen top with no lever geometry. This is the control: it is what the camera literally sees |

A quarter of the clips are meaningless codes such as `qzv 713` instead of phrases. A model that knows English can guess "happy birthday" from a rough shape. It cannot guess a code. The gap between the two tells you how much of the reading is seeing and how much is guessing.

A reading counts as right only if every letter, digit and space matches. Each rate is printed with its count and its 95% interval.

<!-- scoreboard:start -->
Measured 2026-12-17 · reader: a Claude model · 40 synthetic clips · pen-reader 0.1.0

| | Read exactly right | Rate | 95% interval | Characters right |
|---|---|---|---|---|
| **ceiling** | 32 of 40 | 80% | 65% to 90% | 92% |
| **motion+sound** | 28 of 40 | 70% | 55% to 82% | 87% |
| **motion only** | 16 of 40 | 40% | 26% to 55% | 57% |
| **no geometry** | 0 of 40 | 0% | 0% to 9% | 14% |
<!-- scoreboard:end -->

What the table says, in plain words:

- **The geometry is the whole trick.** With it, most short phrases are read exactly. Without it, drawing only what the camera sees, none are.
- **The sound earns its place.** Knowing when the pen is lifted nearly doubles the exact readings.
- **Part of the reading is guessing.** Phrases are read far more often than meaningless codes, even though the pen is tracked just as well. The model is filling gaps with what it knows of English. Digits hold up better than letters.

The full breakdown, and every single reading so you can check them, is in [SCOREBOARD.md](SCOREBOARD.md).

```
python bench/run_bench.py          # 40 clips, about 160 model calls
python bench/run_bench.py --n 10   # a quick pass
```

### What the scoreboard does not show

The test clips are simulations. They prove the tracking, the geometry and the reading hold together when the answer is known. They do not prove a result on a real phone clip, where the pen blurs, the hand covers the pen, and the scratch may be too faint to hear. If you film a real clip and it works, or fails, open an issue with the path picture. Real results will be added to the scoreboard as their own table, never mixed with the synthetic ones.

## Why this matters

If the top of a pen is enough, then a camera does not need to see a page to read it. A PIN written on a form, a signature, a note passed in a meeting: the page can be covered and the writing can still leak. Nobody has to break anything. A camera in the room and a model anyone can rent is the whole kit.

That is worth knowing with a number attached, which is why this ships with a scoreboard and not just a video.

Use it on your own handwriting, or with the consent of the person writing.

## If it is useful

A star helps other people find it. A real clip with its result, working or not, helps more.

## Why we built it

Potestas AI tests what AI systems actually do, not what a demo says they do. A viral clip is a claim. This is the same claim with the count, the interval and the control beside it, and the code so you can check our work.

---

**Potestas AI** · Forensic AI testing · [potestasai.com](https://potestasai.com)
One sealed run per model release: [potestasai.com/assessments](https://www.potestasai.com/assessments) · What we have found: [potestasai.com/findings](https://www.potestasai.com/findings) · The free book, *Your AI Is Safe. Says Who?*: [potestasai.com/book](https://www.potestasai.com/book) · Talk to us: [a 30-minute call](https://calendly.com/joseph-cirello-potestasai/30min)

MIT licence. Joseph Cirello, Potestas AI, 2026.
