# stepgen

Generates ITGMania / StepMania song folders from audio — `.ssc` with five
difficulties, OGG audio, artwork, and a background video.

A Python rewrite of the idea behind [phr00t/AutoStepper](https://github.com/phr00t/AutoStepper),
with two things done differently:

- **Timing is measured, not guessed.** Continuous BPM (never rounded to an
  integer), with the detector's own bias calibrated out against synthetic
  signals and validated against hand-synced charts.
- **Arrows are placed by a foot model.** AutoStepper picks columns with
  `rand.nextInt(4)` and has no idea where either foot is, which makes its
  charts double-step constantly. Here a beam search tracks foot positions and
  scores candidates on double-steps, crossovers, movement, and variety.

## Usage

```bash
python3 stepgen.py --url "https://www.youtube.com/watch?v=ID" \
    --title "Song" --artist "Artist" --pack "My Pack"

python3 stepgen.py --audio song.flac --video mv.mp4 --art cover.png \
    --title "Song" --artist "Artist" --pack "My Pack" --bpm-hint 138
```

Then always:

```bash
python3 review.py "/path/to/Songs/My Pack/Song/song.ssc"
```

Restart ITGMania afterwards — it caches parsed songs, and `stepgen.py` drops
the relevant cache entry but the game only re-reads at startup.

## Layout

| file | role |
|---|---|
| `stepgen.py` | CLI: download, trim, transcode, artwork, video, charts, cache |
| `timing.py` | BPM + beat 0 + the `#OFFSET` to write |
| `analyze.py` | decode, SuperFlux onset envelope, comb-filter tempo fit |
| `drift.py` | onset picking and the regression that pins tempo precisely |
| `octave.py` | half-time vs double-time diagnosis |
| `bands.py` | per-band (kick/snare/hat) onset envelopes |
| `holds.py` | HPSS-based sustain detection |
| `chart.py` | note selection, foot-model placement, `.ssc` measure rendering |
| `assets.py` | banner / background / jacket / trimmed background video |
| `review.py` | independent audit of a generated `.ssc` |
| `calib.py` | detector timing bias vs synthetic ground truth |
| `validate.py` | BPM/offset vs hand-synced charts in the local library |
| `click.py` | metronome overlay for confirming sync by ear |
| `skill/SKILL.md` | Claude Code skill; symlink it into `~/.claude/skills/` |

## Two constants that were measured

Both look like magic numbers and both correct errors far outside any timing
window. Do not "simplify" them — re-derive them.

- `FRAME_OFFSET` (`analyze.py`) — spectral flux peaks once an attack has
  entered the analysis window, near its *trailing* edge, so the naive
  half-window correction is wrong by ~40ms. `calib.py` measures it against
  synthetic hits; expect ~0ms residual bias.
- `ITG_SYNC_BIAS` (`timing.py`) — charts are conventionally synced slightly
  early for cabinet audio latency. Measured at +8.1ms median against 18
  ogg-backed hand-synced charts.

`validate.py` reports per codec. Only the **ogg** rows are meaningful; mp3
charts scatter by 100ms+ from encoder delay, which is why packs standardise
on ogg in the first place.

## Known gaps

- Mines are deliberately not implemented and are not wanted.
- No pattern vocabulary. The search minimises awkwardness, which produces
  comfortable but characterless charts — panel usage comes out almost
  perfectly uniform, where real charts are built from recognisable shapes
  (staircases, box steps). Fixing this needs either hand-authored templates
  or n-grams learned from an existing chart corpus.
- Difficulty meters are estimated from density and read low.
- Tempo octave (90 vs 180 BPM) can't be resolved from the signal alone; pass
  `--bpm-hint` when it matters.
