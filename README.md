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

To regenerate only the charts after changing the charting logic — no
download, transcode, artwork or video re-encode, and the timing (including
any `--bpm-hint` or `--cut`) is read back out of the existing `.ssc`:

```bash
python3 stepgen.py --rechart --title "Song" --pack "My Pack"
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
| `corpus.py` | mines the local chart library for meters and patterns |
| `review.py` | independent audit of a generated `.ssc` |
| `calib.py` | detector timing bias vs synthetic ground truth |
| `validate.py` | BPM/offset vs hand-synced charts in the local library |
| `click.py` | metronome overlay for confirming sync by ear |
| `skill/SKILL.md` | Claude Code skill; symlink it into `~/.claude/skills/` |

## Learning from the local library

`corpus.py` reads the hand-made charts already installed under `Songs/` and
distils two models the generator uses at runtime:

```bash
python3 corpus.py scan    # parse the library -> corpus.json (gitignored)
python3 corpus.py stats   # density by meter, sanity check
python3 corpus.py fit     # -> meter_model.json, ngram_model.json (committed)
```

**Only official DDR packs are learned from** (`PACKS`, overridable with
`--packs`). The community packs in this library are systematically denser than
DDR at the same block rating — their meter 5 sits at 2.34 nps where DDR's sits
at 1.77, and the gap holds all the way up the scale. Mixing them in taught the
model that a given density is easier than DDR would call it, and their step
vocabulary is written for whatever input device the author used rather than for
a pad. The filter also keeps the generator's own output from being read back in
as evidence. Restricting the corpus cut meter MAE from 1.09 to **0.77**, and
within-one from 74% to **87%**.

**Difficulty meters** are regressed against human-assigned ratings rather than
invented: `nps`, `peak_nps`, `burst_nps` and `sqrt(nps)` over 5,042 DDR charts.
The `sqrt` term matters — a purely linear fit over-rates the bottom of the
scale by nearly two points.

**Placement samples rather than minimises.** This is the important one. No cost
function can produce natural charts by minimisation, because the cheapest
sequence is always the most predictable. Measured as cross-entropy under a
model trained on hand-made charts, the old beam search scored 0.78-0.90
nats/note where real charts sit at **1.219** — the output was *more regular
than anything a person writes*, which is exactly what "the patterns repeat"
feels like. Adding a "prefer likely arrows" term to a minimiser makes that
worse. So physical cost and the learned prior become logits and the panel is
drawn from them; bad options keep vanishingly small probability.

Current settings land at 1.07-1.13 on the harder tiers. To re-tune, sweep
`NGRAM_WEIGHT` and the per-tier `physical` weight and watch idiom against
double-step and crossover rates — `review.py` reports all three.

## Rules that exist because of a pad

Everything below Challenge is written for feet, and three of these were found
by playing the output on a real dancepad rather than by reading it. All are
expressed in *beats* rather than seconds where the risk is musical, and in
seconds where the risk is how far a foot has to travel — getting that backwards
has caused a bug in both directions.

- **Runs start on the beat.** A stream that begins on the "and" gives the
  player nothing to sync the first step against; the pulse only appears one
  note in, by which point the wrong foot is leading. `onbeat_bias` breaks
  selection ties toward the beat, and `align_runs` pulls a run's start back
  onto one.
- **No leg switch inside a run** (`DOUBLE_BEATS`). The same foot is not asked
  again until the beat has come back around. This is refused outright, not
  priced: sampling means even an expensive option comes up sometimes, and
  "sometimes" inside an 8th run is a stumble.
- **No jack below Challenge** (`JACK_BEATS`), same reasoning.
- **Holds do not sit over fast work** (`hold_gap`). One foot is pinned, so
  everything underneath is a single-foot run.

On a keyboard none of these cost anything, which is why such charts read as
fine on screen and hurt to actually dance.

**The constraint has to be re-imposed after copying.** `place()` honours all of
this note by note, but `apply_repeats` splices whole measures in afterwards, so
a copied block's opening notes now follow a foot state they were never sampled
against. `fix_footing` re-walks the finished chart and repairs what no longer
foots; `fix_run_starts` does the same for run alignment. This is the single
most repeated bug in this project — holds, the fade gate, jacks and footing
have each been broken this way by a later pass.

`fix_footing` must keep many foot states alive rather than commit to the
cheapest at each note. Whether a run is footable usually depends on which foot
started it, which is not visible until several notes later; a greedy version
diverged from the sampled footing and "repaired" 28% of a chart that was never
broken, flattening panel balance from 0.76 to 0.32.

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
- The n-gram prior is order-3 over columns, so it captures local idiom but
  has no sense of phrase or section — it cannot repeat a motif deliberately
  the way a stepartist does.
- Challenge deliberately keeps jacks, leg switches, off-beat run starts and
  crowded jump landings. It is the one tier that should demand them, and it is
  the least playtested as a result.
- Tempo octave (90 vs 180 BPM) can't be resolved from the signal alone; pass
  `--bpm-hint` when it matters.
