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

## Charting a song, step by step

**1. Build it.** `--url`, `--title`, `--artist` and `--pack` are the whole
requirement; everything else has a default worth trusting on the first pass.

```bash
cd ~/itgmania/stepgen
python3 stepgen.py --url "https://youtu.be/VIDEO_ID" \
    --title "曲名" --artist "Artist" --pack "My Pack" \
    --titletranslit "Kyokumei"      # only when the title is not Latin script
```

The URL is recorded in the `.ssc`, so the song can always be rebuilt later
without hunting for it again. Add `--novideo` to skip the background video —
it is most of the build time.

**2. Audit it.** Never skip this; it catches things that are invisible until
someone is standing on the pad.

```bash
python3 review.py "/path/to/Songs/My Pack/Song/song.ssc"
```

Want `structure OK`, and **zero** in `fast`, `run@8th` and `tight` on
everything below Challenge. Anything else there means a post-processing pass
broke a rule that placement had enforced.

**3. Restart ITGMania.** It caches parsed songs; `stepgen.py` drops the cache
entry but the game only re-reads at startup.

**4. Play it, then adjust.** Every setting below is stored in the `.ssc` and
reused by later rebuilds, so fixes accumulate rather than having to be
repeated:

| symptom | fix |
|---|---|
| steps land off the music | see *When a song feels off-beat* |
| notes over a logo sting or spoken intro | `--starts-at 0:25` |
| song runs on past where it should end | `--cut 2:22` (see *Cutting a song short*) |
| a section is too sparse or too busy | `--sections` (see *Section labels*) |
| one song is far busier than the rest | `--max-chain 2` (see *When one song is denser*) |
| too loud or too quiet against other packs | `--renormalize` |

All of these except the loudness one work through `--rechart`, which reuses
the existing audio, artwork and video:

```bash
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --starts-at 0:25
```

## When a song feels off-beat

**1. Measure it.** The number that matters is the fraction of onsets landing
on the grid:

```bash
python3 -c "
import re,sys; sys.path.insert(0,'.')
import timing
p='/path/to/Songs/My Pack/Song'
t=open(p+'/song.ssc',encoding='utf-8').read()
b=float(re.search(r'#BPMS:0\.000=([\d.]+);',t).group(1))
o=float(re.search(r'#OFFSET:(-?[\d.]+);',t).group(1))
r=timing.resolve(p+'/song.ogg',b)
print(f'sync {1000*(r[\"offset\"]-o):+.1f}ms  resid {r[\"resid_ms\"]:.1f}ms  '
      f'on-grid {100*r[\"used\"]/r[\"total\"]:.0f}%')"
```

- **85–96% on-grid** is healthy. If it still feels wrong the tempo is
  probably in the wrong octave, which is a judgement call rather than an
  error — confirm with `click.py`.
- **Below ~60%** means the tempo is wrong.
- **A large `sync`** (more than a few ms) means the chart disagrees with its
  own audio, which should not happen and is a bug worth reporting.

**2. Find the right tempo by ear** if you do not already know it:

```bash
python3 tap.py --title "Song" --pack "My Pack" --start 30
```

Tap the beat you would clap to. It prints the `--bpm-hint` to use.

**3. Confirm before rebuilding.** `beat0 = -OFFSET + 0.008`:

```bash
python3 click.py ".../song.ogg" 40 10 "[(170.0, 0.026, 'a'), (85.0, 0.026, 'b')]"
```

Writes `click_a.wav` and `click_b.wav` — ten seconds from 0:40 with an
accented 4/4 metronome over the music. Whichever puts the high click on the
musical "one" is the right one.

**4. Apply it.** This re-derives both tempo and beat 0 from the shipped
audio and keeps any `--cut`:

```bash
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --bpm-hint 170
```

### Cutting a song short

`--cut 2:22` ends the song there. The time is on the source timeline, it is
snapped to a measure so the chart does not stop mid-phrase, and two seconds of
fade follow so the audio tapers instead of stopping dead.

At a build this trims the audio and the video as they are encoded. On a
`--rechart` it trims the files already in the folder, which it has to: the
chart ending early does not end the song, because `#LASTSECONDHINT` can only
lengthen a song in ITGMania -- `ReCalculateStepStatsAndLastSecond` seeds the
last second from it and then takes the max against the note data. Left to the
chart alone, the music and the video keep playing under a chart that has
finished.

The first rechart cut copies the untrimmed files aside as `song.master.ogg`
and `bg.master.mp4`, and every later cut works from those. So a cut can be
moved in either direction and undone -- ask for one at or past the end of the
audio and the full media comes back -- and repeated cuts never stack one lossy
encode on the last. The web UI shows where the audio ends for exactly this
reason. Only the audio the *build* trimmed away is unrecoverable; that needs
the source again.

Trimming the tail does not move beat 0, so nothing is re-timed afterwards:
measured across this library it shifts by -1.4ms, the same as a stream copy,
which is the noise floor of `timing.resolve` on a shorter file rather than a
real shift.

### Two failure modes a whole-song number hides

The on-grid fraction is an average, and both of these average out to something
unremarkable. `diagnose.py` checks for them after every build and prints the
command; both were found by playing songs that looked fine on paper.

**A tempo that is merely close.** 青い shipped at 173.21 where 170 was right —
1.9% out, which accumulates to 1.7s over a 91-second song. It measured 55%
on-grid: bad enough to feel wrong on a pad, not bad enough to look like a tempo
error, and none of `timing.RELATIONS` comes near a 1.9% ratio. The signature is
low phase coherence *everywhere* rather than in one section. `local_tempo`
ranks nearby candidates by the resultant length of the onsets wrapped at a 16th
— no beat 0 needed, so the whole sweep is arithmetic on the onset times.

**A spliced section.** Salamin, Salamin came back from a 1-second gap 48ms late
and held that offset to the end. It still measured 92% on-grid, and `diagnose`
said nothing, because two thirds of the song fit perfectly. The signature is a
phase step that *persists*, with coherence staying high — the music is still
rhythmic, it has simply moved. A short slow segment across the join absorbs it:
over `span` seconds, `bpm * (1 - step/span)` arrives exactly `step` later and
carries the rest of the song with it.

Which side of the step is wrong is not always the later one. Where the music
before the jump was on the grid, the tail is displaced and the fix above
applies. Where the music *after* is the part that fits, the intro is the odd
one out, the correction goes the other way, and `diagnose` deliberately prints
no command — the same one would shift a correct chart by the width of the
error.

Both checks gate on loudness and onset count. Quiet intros and fade-outs
produce spurious phase jumps from a handful of scattered onsets; ungated, they
reported 38ms splices on two perfectly healthy songs.

### Songs that cannot be fixed this way

`#BPMS` is written with a single entry, so the whole song is assumed to hold
one tempo and one phase. A song that changes tempo, pauses, or drifts cannot
be represented, and no `--bpm-hint` will rescue it. The signature is a low
on-grid fraction that no candidate tempo improves.

To find out whether it is the whole song or one section, measure how tightly
the onsets cluster on the grid over time — a section that is following a
different pulse drops from ~0.9 to ~0.2:

```python
ph = ((onset_times - beat0) % step) / step * 2 * np.pi
tightness = abs(np.exp(1j * ph).mean())        # per window
```

If only a late section is bad, `--cut` before it. If only the opening is,
`--starts-at` after it. If it is the whole song, it needs a different source
or a different song.

## The UI

```bash
python3 ui.py            # opens http://127.0.0.1:8765
```

Lists every song the generator built, with its BPM, stored on-grid fit and the
per-song settings it carries. Selecting one shows the same audit `review.py`
prints, plus a form for the settings that accumulated from playtesting —
`--bpm-hint`, `--bpms`, `--shift`, `--cut`, `--starts-at`, `--max-chain`,
`--density`, `--grid-scale`. Builds and recharts run as jobs with a progress
bar and a working cancel button.

Standard library only, bound to the loopback interface. A GUI toolkit would
mean per-platform packaging to reach a place a browser already reaches on both.

Two deliberate limits. The list is header-only — it reads each `.ssc` and the
`// stepgen-` markers already in it, never the audio, because `diagnose` costs a
couple of seconds a song and a library-wide scan would take minutes. The timing
check that *does* read the audio is a button, and runs as a job. And only songs
with a `song.ssc` are listed: reference packs name their charts after the song
and are not ours to rechart.

## Installing, and where things are

```bash
pip install -e .          # numpy, scipy, pillow
```

`ffmpeg` and `yt-dlp` are separate — they are programs, not libraries. On
Debian: `apt install ffmpeg` and `pip install yt-dlp`. On Windows neither lands
on `PATH` by default, so either put them there or point at them (below).

Nothing needs configuring if the generator sits inside the ITGMania folder,
which is the layout this assumes: `paths.py` looks for the folder with `Songs/`
in it, starting with this repository's parent. To check what it resolved:

```bash
python3 paths.py
```

Override any of it with an environment variable, or a `stepgen.json` beside the
modules (gitignored). Environment wins:

| variable | `stepgen.json` key | what |
|---|---|---|
| `STEPGEN_ITG_ROOT` | `itg_root` | the folder containing `Songs/` |
| `STEPGEN_SONGS` | `songs` | song folders, if not `<root>/Songs` |
| `STEPGEN_CACHE` | `cache` | ITGMania's parsed-song cache |
| `STEPGEN_FFMPEG` | `ffmpeg` | full path to the binary |
| `STEPGEN_YT_DLP` | `yt-dlp` | ditto |

A portable install keeps `Songs/` and `Cache/` under one root and needs only
`STEPGEN_ITG_ROOT`. A packaged Linux install splits them — songs wherever they
were unpacked, cache under `~/.itgmania` — and that split is detected
automatically, because failing to drop the cache entry makes a rebuild look
like it did nothing.

### Calling it from something other than a terminal

`build()` and `rechart()` take an optional `progress=` (see `progress.py`) that
reports stages and takes a cancellation callback. Passing one also captures the
log lines as events instead of printing them, so the terminal output is
unchanged when you don't:

```python
import stepgen, progress
p = progress.Progress(on_event=print, should_cancel=stop_button.is_set)
stepgen.rechart(outdir, progress=p)
```

Bad input raises `StepgenError` (`errors.py`) rather than `SystemExit`, so a
worker thread can tell "that URL did not work" from a crash. `diagnose.suggest()`
and `review.audit()` already return structured data; only their `report()` and
`main()` wrappers format for a terminal.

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

## Where the chart starts

A lead-in can be perfectly loud and still have nothing to step to — a label
sting, a spoken intro, a long ambient build. The loudness gate only knows
about silence, so tell it directly:

```bash
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --starts-at 0:25
```

`--startsat`, `--silence-until` and `--silenceuntil` are the same flag. The
time is on the source timeline, like `--sections` and `--cut`, and it is
enforced at row precision rather than measure precision — a measure runs a
couple of seconds, which is long enough to leave notes inside a 5-second
label sting. Stored in the `.ssc` and reused by later rebuilds;
`--starts-at ''` clears it.

## When one song is denser than the rest

Most tuning here is pack-wide and calibrated against the DDR charts. A few
songs still land wrong because they carry continuous 8ths where the library
does not, and they come out dense enough to stop being fun on a pad while
every other song is where it should be. Two knobs, both stored in the `.ssc`
and reused by later rebuilds:

```bash
# Cap unbroken 8th runs. 2 leaves 8ths as isolated syncopations.
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --max-chain 2

# Scale the note budget. The only knob that moves the *share* of 8ths.
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --density 0.85

# Halve every tier's grid: same music, quarters instead of 8ths.
python3 stepgen.py --rechart --title "Song" --pack "My Pack" --grid-scale 2
```

The three do different jobs and `--max-chain` is the coarsest. It governs how
*long* a run is, not how many notes there are, and its useful settings are far
apart: on one 123 BPM song a cap of 2 strips the off-beats out entirely at 6%
8ths, 3 lands at 33%, and there is nothing in between — because a run that
starts on a beat can only be cut before another beat.

`--density` is what moves the share of 8ths, and it is arithmetic rather than
preference: a bar holds four quarters, so at 123 BPM a Medium budget of 3.4
nps needs about six notes a bar and a third of them have nowhere to go but
between the beats. No amount of on-beat bias puts them back.

Measured on that song: the default gives 600 notes at 33% 8ths, `--max-chain 2`
gives 435 at 6%, and `--grid-scale 2` gives 446 at 0%. Reach for `--grid-scale`
last — it coarsens every tier and drops Medium to about Easy's density.
`--max-chain=-1` clears it (with the equals sign, or argparse reads `-1` as an
option); `--density 0` clears that.

**A song whose off-beats are as loud as its beats will not respond to any of
them.** Check before reaching for a knob:

```python
q  = env_at(env, tempo.t_of_beat(np.arange(0, nbeats, 1.0)))     # on the beat
e8 = env_at(env, tempo.t_of_beat(np.arange(0.5, nbeats, 1.0)))   # the "and"
print(e8.mean() / q.mean())
```

Around 0.55 the beat is well defined and everything here behaves. Approaching
1.0 the detector is guessing which of the two is the downbeat, `--density`
stops reducing the 8th share because the selector has no reason to prefer
quarters, and the chart can come out a half-beat off with nothing in the
timing statistics to show for it — one song measured 0.95, sat at 92% on-grid,
and still played wrong. A continuous 8th stream hides this completely, so it
only surfaces once the chart is thinned. Fix it with `--shift 0.5` and confirm
with `click.py`; whole-beat shifts move barlines only, but a half-beat shift
moves the notes, which is the point here.


## Loudness

One gain for the whole song, then a true-peak limiter — set in `assets.py`:

```
volume=<TARGET_LUFS - measured>dB, alimiter=limit=-2dB:level=disabled
```

**Do not replace this with `loudnorm`'s `linear=true`.** It reads as the
transparent option and does the opposite: its gain is capped so the output
peak clears the ceiling, so a song whose peak already exceeds it gets turned
*down* however quiet it is. That left the loudest-peaking songs in this
library 4 dB below target while others sat on it — a 5.1 dB spread, with 8 of
21 songs decoding above full scale. Gain-then-limit brings that to 1.8 dB with
every peak under −0.4 dBTP.

`LIMIT_TP` sits below `TARGET_TP` on purpose: Vorbis does not decode back to
the samples it was given, and near a ceiling that difference goes upward —
measured at +0.39 to +1.05 dB here. Limiting to −1.0 ships at −0.6 or worse.

`TARGET_LUFS` is −7.0 because that is where the DDR packs sit (median −7.9,
peaks routinely over 0 dBTP). Match the library, not a streaming standard;
−14 LUFS would leave this pack 6 dB quieter than everything else installed.

## Section labels

Automatic detection decides how dense each part of the song should be. Where
it guesses wrong — a chorus that strips its instruments out, a pre-chorus as
loud as the chorus it feeds — label the sections by hand:

```bash
python3 sections.py --title "Song" --pack "My Pack"   # prints a spec to edit
python3 stepgen.py --rechart --title "Song" --pack "My Pack" \
  --sections "0:00=intro, 0:15=verse, 0:42=chorus, 1:10=silent"
```

Times are on the **source** timeline — what you read off YouTube — and the
silence trimmed from the front is recorded as `// stepgen-head:` so they line
up. They snap to the nearest measure, so whole seconds are precise enough.

Labels are stored in the `.ssc` and reused by every later `--rechart`.
`--sections ''` clears them and returns the song to automatic detection.

Four settings persist this way, each as a `// stepgen-*` comment the game
ignores: `head`, `sections`, `startsat` and `source`. `--source` records where
the audio came from (`--url` fills it in automatically) so a song can be
rebuilt later — nothing else in the folder remembers it, since the download
goes to a temp directory that is cleaned up. Backfill one with
`--rechart --source "https://youtu.be/..."`.

Roles set a density multiplier, from `chorus` at 1.30 down to `break` at 0.65.
**`silent` (or `none` / `skip`) is 0.0** — the chart sits out entirely, on
every difficulty. Use it for a spoken intro, a rubato bridge or a false ending
where even a sparse pulse is wrong. There is no way to sit out on one
difficulty only.

Note that section labels only change *how many* notes a passage gets. They
never move a note in time — if the steps do not land on the music, that is
tempo or offset (`tap.py`, then `--bpm-hint`), and labels will not help.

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
- **No jack faster than a quarter note** (`JACK_BEATS`), same reasoning — but
  floored in wall-clock terms (`JACK_FLOOR`), because whether stepping the same
  arrow twice is comfortable is a question about the foot, not the notation. At
  70 BPM an 8th is 429ms apart, slower than a quarter at 140; banning it there
  while allowing it here is backwards, and the beats-only rule left same-panel
  repeats at 1.5% of steps against DDR's 6.2%.

  A jack is also charged **once**, not three times. The double-step charge,
  the "foot is already standing there" charge and the jack charge each
  independently describe the same fact — that this foot did not move — and
  stacking all three kept jacks under 3% even with the jack charge set to
  zero. Nor is a jack a leg switch: the double-step ban exists to stop the
  lead foot changing mid-run, which is what a player stumbles over, and a
  jack changes nothing. `JACK_BEATS`/`JACK_FLOOR` gate it; `DOUBLE_BEATS`
  does not.
- **Runs have a length limit** (`max_chain`). This is a separate question from
  how many notes a tier gets, and the note budget cannot express it: a measure
  told to hold seven notes in an 8th grid has nowhere to put them but seven
  consecutive 8ths. That produced Medium charts with 45% of their notes inside
  a chain of four or more, against 28% in the DDR charts — same note count,
  and most of what "too dense to enjoy" meant on a pad. DDR spends its 8ths on
  two- and three-note bursts. `cap_runs` breaks over-long chains immediately
  before a beat, so each surviving piece still starts on one.

  The defaults are deliberately mild — they take out runs longer than about
  three beats and cost 6% of the notes — because only two songs in the
  library played as too dense, and a tighter default would rewrite the ones
  that play well. Use `--max-chain` for a song that needs more; it is stored
  with the song like `--grid-scale`.

  **Do not expect a smooth knob.** A run that starts on a beat can only be cut
  before another beat, so an 8th chain either survives at five notes or
  collapses to three. Measured over six songs, caps of 5 and 6 both leave 44%
  of notes inside a chain of four or more, and a cap of 4 drops that to 3.7%.
  There is no setting that lands on DDR's 24%.
- **Stances that reduce your options cost something** (`MOBILITY_WEIGHT`).
  This is the one place the cost function looks a step ahead, and it exists
  because the pad has a trap the sampler cannot otherwise see. Standing with
  both feet in the centre column — one on U, one on D — leaves `is_crossover`
  banning half the ways out: the left foot can no longer reach R, nor the
  right foot L. Every other stance allows all eight moves. So the walk falls
  into the up-down pocket and bounces, and nothing is wrong at the moment of
  any individual step. Generated charts ran U↔D at 27.0% of transitions
  against DDR's 19.3%, and L↔R at 16.6% against 19.9% — the whole surplus sat
  in those two cells.

  Penalising same-axis repeats instead is the obvious reading of the symptom
  and it makes things worse: it charges `LRLR` exactly as much as `UDUD`, and
  since left-right pairs were already the scarcer of the two they vanish
  first. Raising that weight drove the ratio from 1.54 to **9.73** — the
  wrong way — while draining both axes into diagonal steps. Measure the
  transition matrix before believing any story about this.
- **Holds do not sit over fast work** (`hold_gap`). One foot is pinned, so
  everything underneath is a single-foot run.

On a keyboard none of these cost anything, which is why such charts read as
fine on screen and hurt to actually dance.

**The constraint has to be re-imposed after copying.** `place()` honours all of
this note by note, but `apply_repeats` splices whole measures in afterwards, so
a copied block's opening notes now follow a foot state they were never sampled
against. `fix_footing` re-walks the finished chart and repairs what no longer
foots; `fix_run_starts` and `cap_chains` do the same for run alignment and run
length. This is the single most repeated bug in this project — holds, the fade
gate, jacks and footing have each been broken this way by a later pass.

**Passes that remove notes must run before `fix_footing`, not after.** Removing
one note flips which foot leads every note after it, so a trim can turn a run
that alternated cleanly into one that needs a crossover. The footing repair has
to see the notes the player will actually see.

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
