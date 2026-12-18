# pen-reader

**Can an AI read your handwriting just by watching the pen move? We built it and tested it. Verdict: yes, it is real, under the right conditions.**

![A real webcam clip. Two spots on the pen are followed, the path of the tip is rebuilt, and the reading appears.](docs/real_demo.gif)

*A real clip from a cheap webcam. The writer wrote "Hello Joe". The tool followed two spots on the pen, rebuilt the path of the tip, and a vision model that never saw the video read the drawing as "hello Jos". One letter off.*

A clip went around this month: a model was shown a video of a hand writing and worked out the words from the way the pen moved and the sound of the scratch. It looked too good to be true. So we did what MythBusters would do: built it, ran it on our own hand, and kept the misses in.

## The verdict

**It is real.** The first clip the tool could track came back with 8 of 9 characters right, from pen motion alone.

**It is fragile.** Out of four real clips, one was read almost perfectly and three came back wrong or as nothing at all. The same tool reads 28 of 40 simulated clips exactly. The gap between those two numbers is the honest answer to "does it work?"

What decided it:

1. **Write slowly and write big.** The clip that worked was two words on one line, written slowly in large letters. A sentence written at normal speed came out as a scribble.
2. **The camera has to be fast and sharp.** Our webcam said 30 pictures a second and delivered 10, each one smeared. Nothing could be read until that was fixed.
3. **Joined-up writing on one line.** Block capitals and long hand travel both broke it.

The full record is under [Real video](#real-video-four-clips-one-reading) below.

## How it works

1. **Follow the pen.** You click two points on the part of the pen you can see: the top end, and the lowest visible spot. The tool follows both through the video.
2. **Find the hidden tip.** A pen is a rigid stick. If you know where two points on it are, the tip is on the same line, a fixed distance further along. That is school geometry, not AI, and it turns the wobble of the pen top into the path of the tip.
3. **Listen for the scratch.** A pen on paper makes a faint hiss. The tool uses it to tell when the pen is down and when it is lifted, so the path breaks into separate strokes. If the sound is not clean enough to trust, it says so and draws one unbroken line.
4. **Read the path.** The drawn path is handed to a vision model (Claude) with one question: what does this say? The model never sees the video.

Steps 1 to 3 run on your machine with no model and no key. You get a picture of the reconstructed writing either way.

## Try it

```
pip install -r requirements.txt
python -m pen_reader my_clip.mp4 --tracker rigid --demo
```

A window opens on the first frame. Click the top end of the pen, then the lowest part of the pen you can see, then press any key.

You get:

- `my_clip_trace.png`: the reconstructed path of the pen tip
- `my_clip_demo.mp4`: the side-by-side video (camera view, the path being drawn, the reading)
- the reading, printed

The reading step calls the Anthropic API, so it needs `ANTHROPIC_API_KEY` set (or `ant auth login`). Add `--no-read` to skip it and stop at the picture.

### Filming a clip that works

- **Write slowly, in large letters.** About one second a letter, letters two to three lines tall. This is the first thing to get right.
- **Two or three words, on one line, joined up.** Capitals and a jump to a second line are the hard cases.
- **Check your camera's real speed first.** `python -m pen_reader.record --check` counts the pictures it really delivers. Below 20 a second, add light.
- Keep the camera still. A phone propped against a mug is enough, and a phone is usually a better camera than a webcam.
- Use a pen with a clip, a band or a coloured cap. A plain smooth barrel gives the tool nothing to hold on to.
- Hold the pen where you will start before the recording begins. The two points are picked on the first picture.

### Recording from a webcam (Windows)

```
python -m pen_reader.record --check                  # real pictures a second, right now
python -m pen_reader.record clip.mp4 --seconds 15    # three beeps, record, one long beep
python -m pen_reader.record clip.mp4 --fast          # for a webcam that is slow in room light
```

`--fast` forces short exposures. The picture goes dark and grainy, but it comes at a true 30 a second and nothing smears. It puts the camera back on automatic afterwards.

### Options

| Option | What it does |
|---|---|
| `--tracker rigid` | For real video. Follows the whole visible pen as one stick, so it survives the hand sliding and the pen turning in the fingers. The default, `patch`, follows each point alone and is enough for steady clips |
| `--points "x,y x,y"` | Give the two points as pixel positions instead of clicking |
| `--ratio 0.35` | Hidden length of the pen (lowest visible spot to tip) divided by the visible length between your two points. Change it if the letters come out flattened or exaggerated |
| `--view front` | The camera faces the writer, so the page is seen upside down. The default, `auto`, shows the reader the path both ways up and lets it choose |
| `--stretch 1.5` | Stretch the path vertically, for a low camera angle |
| `--no-sound` | Ignore the audio |
| `--no-read` | No model call |
| `--model` | Which Claude model reads the path |

## Real video: four clips, one reading

All four were filmed the same evening, on one consumer webcam, by one writer. The model read each drawing blind: it was given the path picture and nothing else, and the writer said what the words were only after the reading was in.

| Clip | Written | Read as | What happened |
|---|---|---|---|
| 1 | Hello Joe, this is cool How are you | no reading | Camera on automatic: 10 real pictures a second, each smeared. A sentence at normal speed. The path was a scribble |
| 2 | Hello Joe | hello Jos | Camera in fast mode, a true 30 a second. Two words, large and slow. 8 of 9 characters |
| 3 | LOVE You | dirt tracks | Same camera settings. Block capitals: many separate strokes and a hop between each |
| 4 | I am a Cheater | investing | Four words. The hand travelled far and the tracker lost the pen halfway |

What we can say from this, and what we cannot:

- **It can be done.** Clip 2 is a real reading from real pen motion.
- **Slow, large writing and a fast camera made the difference.** Between clip 1 and clip 2 both changed at once: the camera went from 10 real pictures a second to 30, and the writing went from a quick sentence to two slow, large words. We did not test them apart.
- **Slow and large is not enough by itself.** Clip 3 was slow and large too, in capitals, and it failed.
- **The sound step is not proven on a real desk.** On clip 3 the loudest moments were the hand sliding between letters, not the pen writing.
- **One clip is not a rate.** It shows the trick is possible. It does not show how often it works.
- **The page was in view in these clips.** The tool does not use it: it follows two spots on the pen and nothing else. A clip with the page hidden behind a book is the next test.

Two readings of clip 2 were taken. The first, before the tool learned to turn a slanted line of writing flat, was "tell a lot". The second was "hello Jos". Both are on the record here.

## Does it work in simulation?

Real clips are slow to make and the right answer is only known for a handful. `bench/` answers the question at scale with clips where the answer is always known.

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
- **In simulation the sound earns its place.** Knowing when the pen is lifted nearly doubles the exact readings. On a real desk that step is not yet proven (see above).
- **Part of the reading is guessing.** Phrases are read far more often than meaningless codes, even though the pen is tracked just as well. The model is filling gaps with what it knows of English. Digits hold up better than letters.

The full breakdown, and every single reading so you can check them, is in [SCOREBOARD.md](SCOREBOARD.md).

```
python bench/run_bench.py          # 40 clips, about 160 model calls
python bench/run_bench.py --n 10   # a quick pass
```

![One of the synthetic test clips.](docs/demo.gif)

*One of the synthetic test clips. Left: what the camera sees. Right: the rebuilt path of the hidden tip, and the model's reading.*

### Why the two numbers differ

The simulated pen never slides across the page, never turns in the fingers, and is never smeared by a slow camera. A real hand does all three. The first tracker, built on the simulated clips, lost a real pen inside three seconds. The `rigid` tracker was written that evening against real footage. If you film a clip and it works, or fails, open an issue with the path picture. Real results go in their own table, never mixed with the simulated ones.

## Why this matters

If the motion of a pen is enough, then a camera does not need a clear view of a page to read it. A PIN written on a form, a signature, a note passed in a meeting: nobody has to break anything. A camera in the room and a model anyone can rent is the whole kit.

Today that takes slow, careful writing and a good camera. Cameras and models both get better every year. That is worth knowing with a number attached, which is why this ships with its misses and not just the take that worked.

Use it on your own handwriting, or with the consent of the person writing.

## If it is useful

A star helps other people find it. A real clip with its result, working or not, helps more.

## Why we built it

Potestas AI tests what AI systems actually do, not what a demo says they do. A viral clip is a claim. This is the same claim with the count, the control and the failures beside it, and the code so you can check our work.

---

**Potestas AI** · Forensic AI testing · [potestasai.com](https://potestasai.com)
One sealed run per model release: [potestasai.com/assessments](https://www.potestasai.com/assessments) · What we have found: [potestasai.com/findings](https://www.potestasai.com/findings) · The free book, *Your AI Is Safe. Says Who?*: [potestasai.com/book](https://www.potestasai.com/book) · Talk to us: [a 30-minute call](https://calendly.com/joseph-cirello-potestasai/30min)

MIT licence. Joseph Cirello, Potestas AI, 2026.
