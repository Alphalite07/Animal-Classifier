# Getting started — understanding dolphin sounds with code

Dolphins communicate with whistles, echolocation clicks, and burst-pulse
calls. This project turns those sounds into labels a computer can learn from.
Here's the whole idea in plain English — no research jargon required.

## The three steps (that's the whole model)

1. **Chop the audio into 2-second pieces.** Every sound gets judged in short
   windows, like listening to a recording one breath at a time.
2. **Measure simple things about each piece.** How high is the dominant pitch?
   Is the sound a clean musical tone (a whistle) or noisy broadband hiss
   (ocean ambience)? How loud is it, and how does its timbre change over time?
   These are the "features" — numbers a human can reason about.
3. **Let a Random Forest vote.** A Random Forest is hundreds of tiny decision
   trees that each look at the features and vote for a label (whistle / click /
   burst-pulse / ocean noise). The winning vote wins, and the vote share is
   the confidence.

## In the app (no code)

```bash
python run.py        # then open http://localhost:8000
```

Drop a recording (500 MB+ hydrophone files stream fine), click a sample, or
use **Slow Down to Hear Dolphins (0.25×)** to hear whistles that sit above
human hearing. **Simple** mode is the default; the **Research** toggle adds
DSP controls, exact telemetry, and Raven Pro export.

Recordings open on the **full timeline** — drag the minimap brush (or press
**0**) to see the whole file, zoom in with **+/−** or the mouse wheel, and
press **Space** to play back continuously from anywhere (e.g. mid-recording).
Press **?** inside the app for the full shortcut list. The whole-recording
summary at the top always describes the entire file; the verdict below it
describes only the window you're looking at.

Docker (v1.1.0): `docker build -t delphinus:1.1.0 .` then
`docker run -p 8000:8000 delphinus:1.1.0` (add `-e DELPHINUS_PUBLIC_DEMO=1`
for a hardened public deployment — see [SECURITY.md](SECURITY.md)).

## Quickstart in code (10 lines)

```python
from models.beginner_model import SimpleDolphinClassifier

clf = SimpleDolphinClassifier()
clf.fit_builtin_samples()                    # train on built-in samples (or clf.fit("my_wavs/"))
events = clf.predict_file("huge_recording.wav")   # streams 500 MB+ files chunk by chunk
for e in events:
    print(f"{e['start_s']:.0f}s · {e['what']} · {e['confidence_pct']}% · {e['explanation']}")
```

## Choosing a model

| Preset | What it is | When to use it |
|---|---|---|
| **Starter (Fast · CPU)** | `SimpleDolphinClassifier` — features + Random Forest | Learning, quick tests, interpreting *why* a sound was labelled |
| **Standard (Deep Learning)** | SmallCNN + time-roll augmentation | Best measured real-audio accuracy on OpenWhistle (0.650 balanced accuracy) |
| **Research (Pretrained Probe)** | OpenWhistle-Wav2Vec2 frozen embeddings + linear probe | Comparing a modern pretrained model against the above; currently *underperforms* on the small benchmark subset (see `research/EXPERIMENTS.md`) |

## Training on your own sounds

Make one folder per label, drop `.wav` files in, train:

```
my_wavs/
  whistle/      bottlenose1.wav  ...
  click/        click1.wav       ...
  ocean_noise/  ambience1.wav    ...
```

`clf.fit("my_wavs")` prints a plain-English score (held-out accuracy) and
`predict_file` streams recordings of any size without loading them into RAM.

> Honesty note: the built-in samples are *simulated*, generated to validate
> the pipeline. Real hydrophone results live in `research/RESULTS_TABLE.md`
> (OpenWhistle, session-grouped CV) — simulated accuracy is never presented
> as dolphin performance.
