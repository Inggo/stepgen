---
name: stepfile
description: Generate a complete ITGMania/StepMania song folder (.ssc with five difficulties, OGG audio, banner/background/jacket artwork, background video) from a YouTube URL or a local audio file. Use when the user wants to chart a song, make a stepfile, add a song to their ITGMania library, or asks about BPM/offset detection for a rhythm game.
---

# Stepfile generator

Builds a playable ITGMania song folder from audio. Timing is measured against
the signal, not guessed; note placement uses a foot-position model so the
charts alternate feet instead of scattering arrows randomly.

Code lives in `/home/inggo/itgmania/stepgen`. Run everything from that
directory, or give a full path — Python puts the script's own directory on the
import path, so any working directory works. Just make sure the path you pass
resolves: from inside `stepgen/` it is `python3 sections.py`, not
`python3 stepgen/sections.py`.

## Building a song

From YouTube (downloads audio, video and thumbnail automatically):

```bash
cd /home/inggo/itgmania/stepgen
python3 stepgen.py --url "https://www.youtube.com/watch?v=ID" \
    --title "Song Title" --artist "Artist" --pack "Pack Name"
```

From local files:

```bash
python3 stepgen.py --audio path/to/song.flac \
    --video path/to/mv.mp4 --art path/to/cover.png \
    --title "Song Title" --artist "Artist" --pack "Pack Name" \
    --titletranslit "Romanised Title" --artisttranslit "Romanised Artist"
```

Useful flags: `--bpm-hint N` (see below), `--novideo`, `--cut 2:22`,
`--songs-root DIR`.

After changing charting logic, regenerate charts without redoing any of the
expensive work — seconds rather than minutes, and the existing timing,
artwork and video are reused untouched:

```bash
python3 stepgen.py --rechart --title "Song" --pack "My Pack"
```

## Always verify the result

```bash
python3 review.py "/home/inggo/itgmania/Songs/<Pack>/<Song>/song.ssc"
```

`review.py` re-reads the file from disk and re-derives footing independently
of the generator, so a bug in `chart.py` cannot hide from it. Check:

- `structure OK` — no malformed lines, no unmatched hold heads
- `dbl%` and `cross%` in low single digits
- `bal` above ~0.7 — panel usage across L/D/U/R. A low value means the search
  has collapsed onto a subset of the arrows, which has happened before.
- `fast`, `run@8th` and `tight` at **zero** on everything below Challenge.
  These are the pad-playability rules — a leg switch inside a stream, a run
  starting off-beat, and a step crowding a jump landing. Challenge keeps all
  three on purpose. A non-zero value below it means a post-processing pass
  broke something `place()` had enforced.
- `hold-gap` — the fastest gap between notes while a foot is pinned by a hold.
  Below ~350ms on Medium or lower is a hold the player cannot cover.
- `idiom` near **1.2** — cross-entropy against a model trained on hand-made
  charts. *Lower is not better.* Human charts sit at 1.219; scoring well below
  that means the chart is more predictable than anything a person would write,
  which reads as repetitive. Generated charts currently land at 1.07-1.13.

Report these numbers rather than the generator's own output.

## The BPM octave is the one thing to confirm with the user

Tempo detection cannot reliably distinguish 90 from 180 BPM — both fit the
same grid, and a busy 8th-note groove looks identical to a half-time beat.
Getting it wrong does not move any arrow, but it does set the measure length,
and measure lines that disagree with musical bars make later hand-editing
painful.

When it is ambiguous, generate a click track and ask the user which one puts
the accent on the musical "one":

```bash
python3 click.py <audio> <start_s> <length_s> "[(90.0,0.47,'a'),(180.0,0.47,'b')]"
```

Then pass the answer as `--bpm-hint`. Ask about the *downbeat*, not the tempo —
people judge bar position well and tempo octaves badly.

## Gotchas that have already bitten

- **ITGMania caches parsed songs.** A rebuild appears to do nothing until the
  cache entry is dropped. `stepgen.py` does this automatically; if editing a
  `.ssc` by hand, remove `~/.itgmania/Cache/Songs/Songs_<Pack>_<Song>`.
- **Always tell the user to restart ITGMania** after a build.
- **MV rips usually have digital silence** at both ends; the build trims it,
  by a whole number of beats at the head so `#OFFSET` survives untouched.
- **The background video is trimmed to match the audio.** Any change to the
  trim must apply to both or the video drifts.
- **Never round the BPM to an integer.** A 0.01 BPM error accumulates into
  tens of milliseconds by the end of a song.

## Models learned from the user's own library

`corpus.py` mines the installed packs. `meter_model.json` and
`ngram_model.json` are committed; the raw `corpus.json` is not.

```bash
python3 corpus.py scan && python3 corpus.py fit
```

Re-run after the user installs new packs. Difficulty meters come from a
regression against human ratings on the full 1-20 scale — never hand-write a
meter formula, it was badly wrong before this existed.

Only packs matching `corpus.PACKS` (default `DDR`) are learned from. Community
packs rate the same density one to two blocks easier and are written for
whatever input device their author used; including them made generated charts
under-rated and less pad-friendly. Do not widen this to "more data" without
re-checking `corpus.py stats` per pack group first.

Placement **samples** from a distribution rather than minimising a cost. Do not
"optimise" it back into an argmax: the cheapest arrow sequence is always the
most predictable one, and that is what makes generated charts feel mechanical.

## Checking the analysis itself

```bash
python3 calib.py       # detector timing bias against synthetic hits; expect ~0ms
python3 validate.py 20 # BPM/offset vs hand-synced charts in the user's library
```

`validate.py` reports per-codec. Trust only the **ogg** rows — mp3-backed
charts scatter by 100ms+ because of encoder delay, which is exactly why packs
standardise on ogg.

Two constants were measured, not chosen, and must not be "tidied":
`FRAME_OFFSET` in `analyze.py` and `ITG_SYNC_BIAS` in `timing.py`. Re-run the
scripts above after touching the analysis code.

## Known gaps

**Mines are deliberately not implemented — the user does not want them. Do
not add them or propose them.**

Density follows a per-section intensity score that is mostly loudness, so the
loudest section is treated as the peak. That is not always the chorus — a
ballad that strips back, a loud bridge, or a flat compressed master will all
rank wrongly. The fix, when it happens, is to lean harder on how many times a
section recurs rather than how loud it is. Ask the user rather than assuming
the ranking is right.

No pattern vocabulary — the placement search minimises awkwardness, which
yields comfortable but characterless charts; staircases and box steps would
need either hand-authored templates or n-grams learned from the user's
existing packs. Difficulty meters are estimated from density and tend to read
low; they are a starting point, not a verdict.
