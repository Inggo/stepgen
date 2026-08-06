#!/usr/bin/env python3
"""Note selection and foot-aware placement.

Two stages. First pick *when* to step: score every grid slot by onset energy
and take the most salient ones, with a per-measure budget driven by local
rhythmic activity. Then pick *where*: a beam search over foot positions that
keeps the feet alternating and the body facing forward.

The placement model is the part AutoStepper lacks -- it chooses columns with
rand.nextInt(4), which is why its output double-steps constantly.
"""
import copy
import numpy as np
from analyze import onset_envelope, FPS, FRAME_OFFSET, SR
from bands import band_envelopes
import corpus
import structure

# Below this (relative to the song's loudest point) there is nothing to step
# on -- lead-in silence, the gap after the last chord.
SILENCE_DB = -38.0
# Charts stop at the last moment this loud. A fade-out stays well above
# SILENCE_DB while becoming inaudible in practice, so notes kept being placed
# over music the player can no longer hear.
AUDIBLE_DB = -20.0
# A burst has to sit in a genuinely loud passage. Quiet parts can still be
# rhythmically busy, but a run of 16ths there reads as a mistake.
BURST_MIN_DB = -9.0

# Placement samples from a distribution rather than minimising a cost.
#
# Cost minimisation cannot produce natural charts, however good the cost
# function is: the cheapest sequence is always the most predictable one.
# Measured against a model trained on hand-made charts, minimising scored
# 0.78-0.90 nats/note where real charts sit at 1.22 -- the output was more
# regular than anything a person writes. Adding a "prefer likely arrows"
# term to a minimiser makes that worse, not better.
#
# So: physical cost and the learned prior become logits, and the next panel
# is drawn from them. Bad options get vanishingly small probability, which
# keeps charts playable, while the spread among reasonable options restores
# human-like variety.
# Tuned against the corpus. The physical weight is per-tier (see TIERS): the
# harder the chart, the more it lets the learned prior lead. Raising it makes
# charts safer and more repetitive; lowering it does the reverse.
NGRAM_WEIGHT = 1.0
VARIETY_WEIGHT = 0.45
# Stepping the arrow a foot already rests on. Physically this is the easiest
# move on the pad, so the charge is a variety device rather than a cost: it
# stops the search parking one foot on L and the other on R, which costs no
# movement, repeats no panel between consecutive notes, and is a chart with
# no up or down arrows in it.
#
# It is also what keeps L,R,L,R out of the charts -- one occurrence across
# the whole library against 78 in the DDR charts -- so lowering it is the
# obvious fix for that, and it does not work. Measured over six songs, with
# DDR at LRLR+RLRL 5.28%, RUDL+LDUR 6.71%, up/down-to-left/right 0.97 and
# panel balance 0.80:
#
#   2.5   1.91%   8.60%   0.87   0.77      <- here
#   1.5   2.56%   3.83%   0.69   0.76
#   1.0   3.49%   1.27%   0.68   0.72
#   0.5   4.46%   2.23%   0.72   0.70
#
# Left-right alternation does climb, but it arrives by demolishing the
# diagonal patterns it was supposed to sit alongside -- past DDR's rate and
# down to a fifth of it -- while the axis ratio and panel balance both get
# worse. One imbalance traded for another. Whatever is missing here is not
# priced by this term.
HERE_COST = 2.5

# A same-panel repeat is a jack once it comes faster than a quarter note; at
# quarter spacing and slower it is just two steps that happen to share an
# arrow. Expressed in beats rather than seconds because a fixed 300ms is an
# 8th at 99 BPM and a 16th at 200 -- the tempo-blind version let every 8th
# jack through on the slower songs.
JACK_BEATS = 0.75
# ...but never stricter than this in wall-clock terms. Whether stepping the
# same arrow twice is comfortable is a question about the foot, not about the
# notation: at 70 BPM an 8th is 429ms apart, which is slower than a quarter
# note at 140, and refusing it there while allowing it here is backwards.
# The beats-only rule banned every 8th jack at every tempo, and same-panel
# repeats came out at 1.5% of steps against 6.2% in the DDR charts.
JACK_FLOOR = 0.33
# What a permitted same-panel repeat costs, once it is slow enough to be one.
# Calibrated against the DDR charts' 6.2% rather than chosen: the ban decides
# which jacks are possible and this decides how often the sampler takes one.
# 1.5 measures 6.1% against DDR's 6.2%; 1.2 measures 6.0-7.7% and 2.0 measures
# 4.5%. Repeat runs at one setting vary by about +-1.5 points across six
# songs, so do not read a single number here as precise.
JACK_COST = 1.5

# No double-step inside an 8th run: the same foot is only asked again once the
# beat has come back around. Musical for the same reason, and the error runs
# both ways -- a fixed 420ms reads as "no 8th doubles" at 90 BPM but as "no
# quarter doubles either" at 157, which together with a crossover ban leaves
# whole passages with no legal footing at all.
DOUBLE_BEATS = 0.75
# ...floored in wall-clock terms, because past ~200 BPM even a quarter is quick.
DOUBLE_FLOOR = 0.22


def tempo_limits(tier, period):
    """Gap thresholds that depend on the tempo, not only on the tier.

    The top tier opts out of both: a jack and a leg switch mid-stream are
    real techniques, and it is the one difficulty that should demand them.
    """
    if tier.jacks:
        return 0.0, 0.0
    return (min(period * JACK_BEATS, JACK_FLOOR),
            max(DOUBLE_FLOOR, period * DOUBLE_BEATS))


# How often a note is a jump or a hold, given the rest that follows it.
# Measured over 450 official DDR charts (Easy/Medium/Hard): a note followed by
# four beats of rest is emphasised 95% of the time, where mid-run it is 2%.
# Nothing in the generator knew what a phrase ending was, so it emphasised 3%
# of them -- the largest single stylistic gap left against hand-made charts.
#   rest in beats, P(jump), P(hold)
ENDING_RATES = ((4.0, 0.33, 0.63), (2.0, 0.19, 0.21), (0.75, 0.13, 0.06))
# Fraction of the measured rate actually applied. Half to start: matching DDR
# outright would roughly triple the hold count in one step, and this is a
# change to be judged by ear before it is trusted.
ENDING_SCALE = 0.5

ROWS_PER_MEASURE = 48          # 12 per beat: supports both 16ths and 12ths
VALID_ROWS = (4, 8, 12, 16, 24, 32, 48)

# Pad geometry, for movement cost and crossover detection.
PANELS = {0: (0.0, 1.0), 1: (1.0, 0.0), 2: (1.0, 2.0), 3: (2.0, 1.0)}  # L D U R
LEFT, RIGHT = 0, 1
# Which way a panel lies: L/R across, D/U along. A run that never leaves one
# axis reads as a single repeated motion however much the panels alternate --
# one chart held U/D for fourteen notes. The variety term cannot see this: it
# counts repeats of a panel, and L,R,L,R repeats nothing.
AXIS = {0: 0, 3: 0, 1: 1, 2: 1}
AXIS_WEIGHT = 1.6


class Difficulty:
    def __init__(self, name, meter, step_rows, nps, jumps, jump_gap, crossovers,
                 holds=0.0, hold_rate=0.03, physical=0.25, jump_rest=1.0,
                 jump_rest_secs=0.0, burst_rows=None, burst_rate=0.0,
                 jacks=False, hold_gap=0.0, onbeat_bias=0.0,
                 ending_scale=0.0, max_chain=0):
        self.name = name          # StepMania difficulty slot
        self.meter = meter        # displayed block rating
        self.step_rows = step_rows  # grid divisor: 12=4ths, 6=8ths, 3=16ths
        self.nps = nps            # target notes per second in busy sections
        self.jumps = jumps        # fraction of notes allowed to become jumps
        self.jump_gap = jump_gap  # minimum seconds between jumps
        self.crossovers = crossovers  # crossover cost; inf disallows them
        # Steps the free foot may carry while the other is pinned by a hold.
        # 0 disables holds for the tier.
        self.holds = holds
        self.hold_rate = hold_rate   # holds as a fraction of notes
        # How strongly physical cost outweighs the learned prior when
        # sampling. Easy charts should be predictable, so they lean on the
        # physical model; harder charts can afford the variety.
        self.physical = physical
        # Clear space required after a jump, as the larger of a beat count
        # and an absolute time. You land on two feet, so the next note always
        # means moving a foot to a panel neither is on.
        #
        # Both are needed. A foot takes roughly fixed wall-clock time to move,
        # so a beats-only rule means "half a beat" is a comfortable 333ms at
        # 90 BPM and an impossible 152ms at 198 BPM -- the same setting reads
        # as fine on one song and dangerous on another. A seconds-only rule
        # loses the musical spacing that makes the lower tiers readable.
        self.jump_rest = jump_rest
        self.jump_rest_secs = jump_rest_secs
        # Finer grid allowed in a minority of measures, and how many.
        # Without this a tier's whole vocabulary is one note colour, and a
        # difficulty differs from the one below it only in how many notes it
        # has -- which reads as the same chart, slightly busier.
        self.burst_rows = burst_rows
        self.burst_rate = burst_rate
        # Whether the same panel may repeat back-to-back at speed, and by the
        # same token whether a leg switch may land mid-stream (see
        # tempo_limits). Both are real techniques that belong to the top tier;
        # below it a run should alternate and travel across the pad.
        #
        # Both are refused outright rather than priced. A cost is the wrong
        # tool: sampling from logits means even an expensive option comes up
        # sometimes, and "sometimes" inside an 8th run is what a player feels
        # as an impossible step. On a keyboard neither costs anything, which
        # is why such charts read as fine on screen and hurt to dance.
        self.jacks = jacks
        # Minimum gap between notes anywhere inside a hold. One foot is pinned,
        # so everything underneath is a single-foot run -- the free foot has to
        # cover twice the ground with half the limbs.
        self.hold_gap = hold_gap
        # How strongly a note on the beat is preferred over one between beats,
        # in units of the measure's mean salience. Off-beat notes are only
        # comfortable once the pulse is already established underneath them.
        self.onbeat_bias = onbeat_bias
        # Share of ENDING_RATES applied when marking the end of a phrase.
        # 0 leaves the tier alone.
        self.ending_scale = ending_scale
        # Longest unbroken chain of faster-than-quarter notes. 0 means no cap.
        #
        # This is a separate question from how many notes a tier gets, and the
        # note budget cannot answer it: a measure told to hold seven notes in
        # an 8th grid has nowhere to put them but seven consecutive 8ths.
        # Across the pack that produced charts where 45% of Medium's notes sat
        # inside a chain of four or more, against 28% in the DDR charts -- and
        # a fat tail of five- and seven-note chains that DDR does not have at
        # all. DDR spends its 8ths on two- and three-note bursts: a pickup
        # into a beat, a syncopation off one. Same note count, different
        # chart, and the difference is most of what "too dense to enjoy"
        # meant on a pad.
        #
        # The pack-wide defaults are deliberately mild -- they take out runs
        # longer than about three beats and cost 6% of the notes -- because
        # only two songs in the library were reported as too dense and a
        # tighter default would rewrite the ones that play well. Songs that
        # need more get --max-chain.
        #
        # Do not expect a smooth knob. A run that starts on a beat can only be
        # cut before another beat, so an 8th chain either survives at five
        # notes or collapses to three: measured over six songs, caps of 5 and
        # 6 both leave 44% of notes inside a chain of four or more, and 4
        # drops that to 3.7%. There is no setting that lands on DDR's 24%.
        self.max_chain = max_chain


TIERS = [
    Difficulty("Beginner",  1, 12, 1.2, 0.000, 0.0, np.inf, 0.0, 0.000, 1.10, 2.0, 0.00,
               onbeat_bias=1.00),
    # Easy needs 8ths: at slower tempos a 4ths-only chart hits the same
    # density ceiling as Beginner and the two become indistinguishable.
    Difficulty("Easy",      3,  6, 2.0, 0.000, 0.0, np.inf, 2.0, 0.060, 0.80, 2.0, 0.00,
               hold_gap=0.45, onbeat_bias=0.80, ending_scale=ENDING_SCALE,
               max_chain=6),
    Difficulty("Medium",    5,  6, 3.4, 0.015, 2.4, np.inf, 3.0, 0.055, 0.50, 1.0, 0.00,
               hold_gap=0.35, onbeat_bias=0.55, ending_scale=ENDING_SCALE,
               max_chain=6),
    # Hard is where the absolute floor does the work: 300ms lets a jump into
    # an 8th through at 90 BPM, where there is time for it, and blocks the
    # same pattern at 138 and above, where there is not.
    Difficulty("Hard",      8,  6, 5.2, 0.035, 1.6, 14.0,   4.0, 0.045, 0.30, 0.4, 0.30,
               burst_rows=3, burst_rate=0.18,
               hold_gap=0.20, onbeat_bias=0.25, ending_scale=ENDING_SCALE,
               max_chain=10),
    Difficulty("Challenge", 11, 3, 8.0, 0.060, 1.0,  7.0,   6.0, 0.045, 0.25, 0.0, 0.15,
               jacks=True, ending_scale=ENDING_SCALE),
]


def env_at(env, times):
    """Sample an onset envelope at arbitrary times, undoing the frame offset."""
    f = np.clip((np.asarray(times) - FRAME_OFFSET) * FPS, 0, len(env) - 2)
    i0 = np.floor(f).astype(np.int64)
    frac = f - i0
    return env[i0] * (1 - frac) + env[i0 + 1] * frac


def loudness_db(y, times, win=0.125):
    """Per-row loudness relative to the song's peak.

    Onset salience cannot stand in for this: it is near zero during a held
    chord as well as during silence, so it says nothing about whether there
    is music playing at a given moment.
    """
    w = int(SR * win)
    n = max(1, len(y) // w)
    rms = np.array([np.sqrt((y[i * w:(i + 1) * w] ** 2).mean()) for i in range(n)])
    db = 20 * np.log10(rms + 1e-12)
    db -= db.max()
    idx = np.clip((np.asarray(times) / win).astype(np.int64), 0, n - 1)
    return db[idx]


def build_grid(y, tempo, duration):
    """Score every 48th-note slot by onset energy, per band."""
    total = onset_envelope(y)
    bands = band_envelopes(y)
    measures = max(1, int(tempo.beat_of_t(duration) // 4))

    rows = np.arange(measures * ROWS_PER_MEASURE)
    times = tempo.t_of_beat(rows / (ROWS_PER_MEASURE / 4))

    return {
        "measures": measures, "rows": rows, "times": times,
        "salience": env_at(total, times),
        "low": env_at(bands["low (kick)"], times),
        "mid": env_at(bands["mid (snare)"], times),
        "loudness": loudness_db(y, times),
        "tempo": tempo,
    }


def activity(grid, window_measures=2):
    """Local rhythmic activity per measure, normalised to [0,1].

    Deliberately driven by onset density rather than loudness: a half-time
    chorus is loud but sparse, and note count should follow the drums.
    """
    sal = grid["salience"].reshape(grid["measures"], ROWS_PER_MEASURE)
    per_measure = sal.mean(axis=1)
    k = max(1, window_measures)
    kernel = np.ones(k) / k
    smooth = np.convolve(per_measure, kernel, mode="same")
    lo, hi = np.percentile(smooth, 10), np.percentile(smooth, 90)
    return np.clip((smooth - lo) / (hi - lo + 1e-9), 0.0, 1.0)


def select(grid, tier, act, section_mult=None, start_row=0, src_map=None):
    """Choose which rows get a note, measure by measure."""
    measures, tempo = grid["measures"], grid["tempo"]
    sal = grid["salience"]
    # Per measure now: under a tempo map a bar is not the same length twice.
    # Taken as four times the local period rather than as a difference of two
    # times -- the product is what the constant-tempo code computed, so a song
    # with one tempo comes out bit-identical rather than a rounding step away.
    measure_seconds = 4 * np.array([tempo.period_at_beat(4 * m)
                                    for m in range(measures)])

    # A measure's budget scales with local activity, floored so quiet
    # sections still get a sparse pulse rather than nothing, then scaled by
    # how intense its section is overall.
    #
    # Local activity alone measures attack density, which is close to
    # uncorrelated with how intense a passage feels (+0.13 against loudness
    # on Bubblin'). A chorus built from sustained sound scores *lower* than
    # the verse before it and ends up with half the notes, which is backwards
    # from how charts are written.
    budget = (0.60 + 0.40 * act) * tier.nps * measure_seconds
    if section_mult is not None:
        budget = budget * section_mult

    loud = grid["loudness"]
    audible = np.where(loud > AUDIBLE_DB)[0]
    last_audible = audible[-1] if len(audible) else len(loud)

    # Pick the measures that earn a burst: those whose onsets actually fall
    # between the 8ths. Scattering 16ths wherever there is room would just be
    # noise; a burst has to be something the music is already doing.
    bursts = set()
    if tier.burst_rows and tier.burst_rate > 0:
        score = []
        for m in range(measures):
            base = m * ROWS_PER_MEASURE
            between = [sal[base + r]
                       for r in range(0, ROWS_PER_MEASURE, tier.burst_rows)
                       if r % tier.step_rows != 0]
            s = float(np.mean(between)) if between else 0.0
            # Weight by how intense the passage actually is. Onset salience
            # is normalised against its local surroundings, so a mellow
            # section with a light hi-hat scores as highly as a loud one --
            # which is how a burst landed in a quiet part of the song.
            if loud[base:base + ROWS_PER_MEASURE].max() < BURST_MIN_DB:
                s = 0.0
            if section_mult is not None:
                s *= float(section_mult[m])
            score.append(s)
        # A burst measure gets copied into every repeat of its section, so
        # seeding `rate` of them lands nearly twice that many in the finished
        # chart -- 34% where 18% was asked for, arriving as runs of four bars.
        # Count each seed as itself plus its copies, and never place two side
        # by side: a burst is an accent, and four in a row is a stream.
        copies = {}
        dest = set()
        for st, srcm, ln in structure.spans(src_map or {}):
            for k in range(ln):
                dest.add(st + k)
                copies[srcm + k] = copies.get(srcm + k, 0) + 1
        burst_budget = measures * tier.burst_rate
        ranked = [int(m) for m in np.argsort(score)[::-1] if score[m] > 0]
        used = 0.0
        for m in ranked:
            if used >= burst_budget:
                break
            if m in dest:
                continue          # it will inherit its source's burst
            if (m - 1) in bursts or (m + 1) in bursts:
                continue
            bursts.add(m)
            used += 1 + copies.get(m, 0)

    chosen = []
    for m in range(measures):
        base = m * ROWS_PER_MEASURE
        if base > last_audible:
            break
        if loud[base:base + ROWS_PER_MEASURE].max() < SILENCE_DB:
            continue
        step = tier.burst_rows if m in bursts else tier.step_rows
        rows = [r for r in range(0, ROWS_PER_MEASURE, step)]
        # Break towards the beat. Salience alone will take a syncopated hit
        # over the downbeat it sits next to whenever it is a hair louder, and
        # a chart built that way asks the player to find the pulse from notes
        # that are not on it. Scaled by the measure's own mean so the bias
        # means the same thing in a quiet passage as in a loud one.
        bias = tier.onbeat_bias * float(np.mean([sal[base + r] for r in rows]))
        scored = sorted(rows, key=lambda r: -(sal[base + r]
                                              + (bias if r % 12 == 0 else 0.0)))
        # A burst measure needs the extra notes too, or the finer grid just
        # spreads the same count around and no run appears.
        n = int(round(budget[m] * (1.6 if m in bursts else 1.0)))
        if n <= 0:
            continue
        keep = []
        for r in scored[:]:
            if len(keep) >= n:
                break
            # Gate per row, not per measure. The first and last measures of a
            # song straddle the boundary between silence and music, so a
            # measure-level test happily drops notes into the lead-in or the
            # fade-out. Downbeats are worth keeping, but not in silence.
            if base + r < start_row:
                continue          # before the song proper starts
            if loud[base + r] < SILENCE_DB or base + r > last_audible:
                continue
            if sal[base + r] <= 0.0 and r != 0:
                continue
            keep.append(r)
        # If the salient rows could not fill the budget, fall back to the beat.
        #
        # A row is skipped when the onset detector finds nothing on it, which
        # is right for picking *which* offbeats to use and wrong when a whole
        # bar is sustained -- a held chord has no attacks in it at all, so the
        # bar comes out with two notes in it and reads as a hole in the chart.
        # The quarter note is always a defensible place to step: it is the
        # pulse the player is already following. Capped by the same budget, so
        # this only lifts bars that fell short, never pushes any past target.
        if len(keep) < n:
            for r in range(0, ROWS_PER_MEASURE, 12):
                if len(keep) >= n:
                    break
                if r in keep or base + r < start_row:
                    continue
                if loud[base + r] < SILENCE_DB or base + r > last_audible:
                    continue
                keep.append(r)
        for r in sorted(keep):
            chosen.append(base + r)
    # Cap after aligning, not before: align_runs pulls a run's start back onto
    # the beat, which makes the run one note longer than the cap just allowed.
    return cap_runs(align_runs(chosen, loud, tier, floor=start_row), tier)


def align_runs(chosen, loud, tier, chain=6, min_run=3, floor=0):
    """Make every run of fast notes begin on a beat.

    A stream that starts on the "and" gives the player nothing to sync the
    first step against -- the pulse only appears one note in, by which point
    the wrong foot is already leading. Real charts start runs on the beat and
    let the syncopation happen inside them.

    Preferred fix is to pull the run's start back onto the beat before it,
    which keeps the run's length. Only when that slot is unusable does the
    leading off-beat note get dropped instead.
    """
    if not chosen or tier.onbeat_bias <= 0:
        return chosen
    rows, taken, out = sorted(chosen), set(chosen), []
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1] - rows[j] <= chain:
            j += 1
        run = rows[i:j + 1]
        if len(run) >= min_run and run[0] % 12:
            beat = run[0] - run[0] % 12
            # `floor` keeps the pull-back from reaching behind the point the
            # song starts -- otherwise a run beginning on the first note would
            # plant one in the silence just before it.
            if (beat >= floor and beat not in taken and run[0] - beat <= chain
                    and loud[beat] >= SILENCE_DB):
                taken.add(beat)
                run = [beat] + run
            else:
                while run and run[0] % 12:
                    taken.discard(run[0])
                    run.pop(0)
        out.extend(run)
        i = j + 1
    return out


def _split_chains(rows, quarter=12):
    """Partition rows into maximal runs of evenly spaced fast notes.

    Evenly spaced, not merely close together. Taking any gap under a quarter
    as continuous looks equivalent and is not: removing one note from a 16th
    run leaves an 8th behind, which is still under a quarter, so the run would
    be judged unbroken however many notes were taken out of it and the cap
    would never bite on a burst measure. Against the run's own spacing that
    same gap is a break, which is also what it sounds like -- the stream stops
    and the player re-anchors.
    """
    out, i = [], 0
    rows = sorted(rows)
    while i < len(rows):
        j, step = i, None
        while j + 1 < len(rows):
            gap = rows[j + 1] - rows[j]
            if gap >= quarter or (step is not None and gap != step):
                break
            step = gap
            j += 1
        out.append(rows[i:j + 1])
        i = j + 1
    return out


def _thin_chain(chain, cap):
    """Drop notes from one chain until no surviving piece is longer than `cap`.

    Breaks are taken immediately before a beat wherever possible, so each
    piece left behind still starts on one -- the same property align_runs
    exists to guarantee, and it would be undone by cutting anywhere else.
    Dropping the note *before* the downbeat is also the musical choice: it is
    the approach that goes, and the beat it was leading into survives.
    """
    kept, since = [], 0
    for r in chain:
        if since >= cap:
            if r % 12:
                since = 0             # this note is off the beat: drop it
                continue
            if kept and kept[-1] % 12:
                kept.pop()            # drop the approach into this downbeat
                kept.append(r)
                since = 1
                continue
            # Every note in reach is on a beat, so there is nothing to drop
            # that would not leave a hole in the pulse. Let it run long.
        kept.append(r)
        since += 1
    return kept


def cap_runs(chosen, tier, quarter=12):
    """Limit how long a chain of faster-than-quarter notes may run.

    See Difficulty.max_chain for why this is not something the note budget can
    express. Runs are found by spacing rather than by note colour so that a
    burst measure's 16ths count as the same kind of thing.
    """
    if not tier.max_chain or not chosen:
        return chosen
    out = []
    for chain in _split_chains(chosen, quarter):
        out.extend(_thin_chain(chain, tier.max_chain)
                   if len(chain) > tier.max_chain else chain)
    return out


def is_crossover(lf, rf):
    return PANELS[lf][0] > PANELS[rf][0]


def _mobility(lf, rf):
    """How many of the eight (foot, panel) moves a stance still allows."""
    return sum(not is_crossover(p if foot == LEFT else lf,
                                p if foot == RIGHT else rf)
               for foot in (LEFT, RIGHT) for p in range(4))


# Precomputed, and consulted for every candidate step.
MOBILITY = {(a, b): _mobility(a, b) for a in range(4) for b in range(4)}
MOBILITY_MAX = max(MOBILITY.values())
# Charged for how much freedom the *resulting* stance gives up.
#
# This is the one place the cost function looks a step ahead, and it is here
# because without it the pad has a trap the sampler cannot see. Standing with
# both feet in the centre column -- one on U, one on D -- leaves is_crossover
# banning half the ways out: the left foot may no longer reach R, nor the
# right foot L. Every other stance allows all eight moves. So the walk falls
# into the up-down pocket and bounces there, and a per-note cost has no way
# to know, because at the moment of the step nothing is wrong.
#
# Measured, this was the whole of the difference against DDR. Generated
# charts ran U-to-D and D-to-U at 27.0% of transitions against DDR's 19.3%,
# and L-to-R and R-to-L at 16.6% against 19.9% -- the surplus sat in exactly
# those two cells and nowhere else.
#
# Penalising same-axis repeats instead, which is the obvious reading of the
# symptom, makes it worse rather than better: it charges L,R,L,R exactly as
# much as U,D,U,D, and since left-right pairs were already the scarcer of the
# two they disappear first. Raising that weight moved the ratio from 1.54 to
# 9.73 in the wrong direction while draining both axes into diagonal steps.
#
# 0.8 measures 0.94 against DDR's 0.97, over six songs spanning 71-160 BPM.
# Either side: 0.6 gives 1.11, 1.0 gives 0.89, 1.3 gives 0.83, 2.0 gives 0.65.
# Monotone and gentle throughout, so this is a calibration rather than a
# knife edge.
#
# Calibrate it on real songs. A synthetic uniform 8th-note run says 2.0, and
# is wrong by more than a factor of two: real charts carry rests, quarters
# and repeated sections, and the pocket this term prices is one the sampler
# only falls into when it has a long unbroken run to fall into it during.
MOBILITY_WEIGHT = 0.8


def dist(a, b):
    ax, ay = PANELS[a]
    bx, by = PANELS[b]
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def assign_holds(rows, times, sustains, tier, tempo, jump_rows, bounds=()):
    """Map detected sustains onto selected rows. Returns row -> length in rows.

    A hold pins one foot, so the other has to carry everything underneath it.
    Holds therefore belong in sparse passages -- anywhere busier and the free
    foot is running a stream on its own, which is a Challenge-level technique.
    """
    if tier.holds <= 0 or not rows:
        return {}
    rowset = sorted(rows)
    budget = max(1, int(len(rowset) * tier.hold_rate))
    # Strongest sustains first, so the budget buys the most musical ones.
    ranked = sorted(sustains, key=lambda s: -s[2])

    out = {}
    for t, beats, _ in ranked:
        if len(out) >= budget:
            break
        # Snap to the nearest selected row, but only if it is genuinely close.
        cand = min(rowset, key=lambda r: abs(times[r] - t))
        if (abs(times[cand] - t) > tempo.period_at_beat(cand / 12.0) * 0.25
                or cand in jump_rows):
            continue
        length = int(round(beats * 12))
        # Never let a hold straddle a repeat boundary. apply_repeats copies
        # whole measure ranges, so a hold reaching past the edge loses its
        # release and gets demoted back to a plain step -- which was quietly
        # removing most holds in the chart.
        crossing = [b for b in bounds if cand < b < cand + length]
        if crossing:
            length = min(crossing) - cand
            if length < 24:               # under two beats is not a hold
                continue
        under = [r for r in rowset if cand < r < cand + length]
        if len(under) > tier.holds:
            continue
        # Everything under a hold is danced on one foot, so it has to be
        # slower than the same figure would be on two. The head counts: the
        # step into a hold is the moment the free foot is furthest away.
        if tier.hold_gap > 0 and under:
            span = np.array([cand] + under)
            if np.diff(times[span]).min() < tier.hold_gap:
                continue
        # Keep holds apart; back to back they stop reading as accents.
        if any(abs(cand - o) < max(length, L) + 48 for o, L in out.items()):
            continue
        # End the hold on the tier's own grid, one step short of where the
        # sustain actually stops. A fixed three-row trim was a 16th, which is
        # off-grid for any tier coarser than that and forced whole measures to
        # be written as 16ths when every note in them was a quarter.
        step = tier.step_rows
        out[cand] = max(step, (length // step) * step - step + step)
        if out[cand] >= length:
            out[cand] = max(step, ((length - 1) // step) * step)
    return out


def step_cost(foot, p, lf, rf, last, recent, pin, gap, tier, limits):
    """Physical awkwardness of stepping on panel `p` with `foot`.

    Returns None when the move is outright disallowed for this difficulty.
    """
    here = lf if foot == LEFT else rf
    other = rf if foot == LEFT else lf
    c = 0.0
    # A jack is one foot stepping one arrow twice running, and that is a
    # single event rather than three. The double-step charge below, the
    # "foot is already standing there" charge, and the jack charge itself
    # each independently describe *the same fact* -- that this foot did not
    # move -- and stacking all three priced the technique out of the charts:
    # same-panel repeats came out at 1.5% of steps against DDR's 6.2%, and
    # stayed under 3% even with the jack charge set to zero, because the
    # other two were doing the work.
    #
    # It is also not a leg switch. The double-step ban exists to stop the
    # lead foot changing mid-run, which is what a player stumbles over; a
    # jack changes nothing, it repeats. So the jack limit is the right gate
    # for it and the double-step limit is not.
    jack = last == foot and p == here and bool(recent) and recent[-1] == p
    # Same foot twice is a double-step. Time to reset makes it survivable,
    # never free. While a foot is pinned by a hold the other has no choice,
    # so charging for it would be charging for something forced.
    if last == foot and pin is None and not jack:
        # The other foot is always a candidate here, so refusing this one can
        # never empty the candidate list.
        if gap < limits[1]:
            return None
        c += 12.0 if gap < 0.25 else \
             8.0 if gap < 0.50 else \
             4.0 if gap < 1.00 else 1.5
    if p == here and not jack:          # foot is already standing there
        c += HERE_COST if gap >= 0.25 else 2 * HERE_COST
    if recent and recent[-1] == p:
        # At speed this is a jack. A cost alone is not enough: scaled by a
        # low physical weight it still leaves roughly a one-in-three chance,
        # which is how bursts ended up hammering one arrow.
        if gap < limits[0] and not tier.jacks:
            return None
        c += JACK_COST if gap >= 0.25 else 4.0
    if p == other and pin is None:
        c += 2.0
    nlf = p if foot == LEFT else lf
    nrf = p if foot == RIGHT else rf
    if is_crossover(nlf, nrf):
        if not np.isfinite(tier.crossovers):
            return None
        # Priced by the tier, and not also by mobility: a crossed stance is
        # short of options precisely because it is crossed, so charging both
        # is charging twice for one fact -- and on the two tiers that allow
        # crossovers at all it would price them out of the vocabulary.
        c += tier.crossovers
    else:
        c += MOBILITY_WEIGHT * (MOBILITY_MAX - MOBILITY[(nlf, nrf)])
    c += dist(here, p) * (0.5 if gap >= 0.2 else 1.8)
    c += VARIETY_WEIGHT * recent.count(p)
    if len(recent) >= 3 and all(AXIS[q] == AXIS[p] for q in recent[-3:]):
        c += AXIS_WEIGHT
    return c


def _sample(rng, logits):
    z = np.asarray(logits, dtype=float)
    z -= z.max()
    w = np.exp(z)
    return int(rng.choice(len(w), p=w / w.sum()))


def place(rows, times, grid, tier, sustains=(), bounds=(), beam=24, seed=0):
    """Sample foot positions note by note. Returns panels and hold lengths."""
    rng = np.random.default_rng(seed)
    low, mid = grid["low"], grid["mid"]
    tempo = grid["tempo"]
    try:
        ngram = corpus.get_ngram_model()
    except (OSError, ValueError):
        ngram = None          # no corpus scanned; fall back to physics only

    # Jumps go on the strongest kick+snare coincidences, but only on beats
    # and never bunched up -- clustered jumps are what makes a chart feel
    # like it is throwing doubles at you rather than accenting anything.
    jump_rows = set()
    if tier.jumps > 0 and rows:
        eligible = [r for r in rows if r % 12 == 0]
        eligible.sort(key=lambda r: -(low[r] * mid[r]))
        budget = int(len(rows) * tier.jumps)
        taken = []
        for r in eligible:
            if len(taken) >= budget:
                break
            t = times[r]
            if any(abs(t - times[o]) < tier.jump_gap for o in taken):
                continue
            taken.append(r)
        jump_rows = set(taken)

    hold_at = assign_holds(rows, times, sustains, tier,
                           tempo, jump_rows, bounds)

    # state: (lf, rf, last_foot, recent_panels) -> (cost, path)
    #
    # `recent` is what stops the search collapsing onto "left foot parks on L,
    # right foot parks on R". That costs zero movement and never repeats a
    # panel between *consecutive* notes, so without a variety term it is the
    # global optimum -- and it is a chart with no up or down arrows in it.
    lf, rf, last, recent, pin, until = 0, 3, None, (), None, -1
    path = []
    rest_until = -1e9

    for i, r in enumerate(rows):
        gap = times[r] - times[rows[i - 1]] if i else 1.0
        period = tempo.period_at_beat(r / 12.0)
        limits = tempo_limits(tier, period)
        hold_len = hold_at.get(r)
        # Release *after* the end row, not on it. to_events writes the hold's
        # release character at row `until`; releasing on that row lets a note
        # land there and overwrite it, leaving the hold permanently open.
        if pin is not None and r > until:
            pin, until = None, -1

        # Clear the landing after a jump. Dropping the note is right rather
        # than moving it: the alternative is a lunge off a two-foot landing.
        if times[r] < rest_until and r not in jump_rows:
            path.append(((), None))
            continue

        if r in jump_rows and pin is None:
            pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)
                     if not is_crossover(a, b)]
            logits = [-tier.physical * (dist(lf, a) + dist(rf, b))
                      for a, b in pairs]
            a, b = pairs[_sample(rng, logits)]
            lf, rf, last = a, b, None
            recent = (recent + (a, b))[-4:]
            rest_until = times[r] + max(tier.jump_rest * period,
                                        tier.jump_rest_secs)
            path.append(((a, b), None))
            continue

        cands, logits = [], []
        for foot in (LEFT, RIGHT):
            # A pinned foot cannot step, and cannot start another hold.
            if pin == foot or (hold_len and pin is not None):
                continue
            other = rf if foot == LEFT else lf
            for p in range(4):
                if pin is not None and p == other:
                    continue              # that panel is being held down
                c = step_cost(foot, p, lf, rf, last, recent, pin, gap, tier,
                              limits)
                if c is None:
                    continue
                lp = ngram(recent)[p] if (ngram is not None and recent) else 0.0
                cands.append((foot, p))
                logits.append(NGRAM_WEIGHT * lp - tier.physical * c)

        if not cands:
            # The sampler can walk into a stance with no legal move at all --
            # both feet on the same panel with the alternating foot facing a
            # jack, say. Dropping the note is the right call; leaving the
            # stance untouched is not. Nothing updates, so the next note is
            # stuck identically, and the chart keeps dropping until a gap long
            # enough to lift the double-step ban happens along: one song lost
            # 26 notes across five bars, two of which emptied completely.
            #
            # A dropped note is a rest, and after a rest either foot may lead.
            # Clearing it costs one note instead of a bar and, unlike relaxing
            # the bans, cannot introduce the leg switch the ban exists to
            # prevent -- trying that put four of them into a Medium chart.
            last = None
            path.append(((), None))
            continue

        foot, p = cands[_sample(rng, logits)]
        if foot == LEFT:
            lf = p
        else:
            rf = p
        last = foot
        recent = (recent + (p,))[-4:]
        if hold_len:
            pin, until = foot, r + hold_len
        path.append(((p,), hold_len))

    return path


def to_events(rows, path, measures):
    """Flatten the search path into row -> {column: note character}."""
    total = measures * ROWS_PER_MEASURE
    events = {}
    for r, (panels, hold_len) in zip(rows, path):
        for c in panels:
            # Never clobber a hold release with a fresh step.
            if events.get(r, {}).get(c) == "3":
                continue
            events.setdefault(r, {})[c] = "1"
        if hold_len:
            c = panels[0]
            end = r + hold_len
            if end < total:
                events[r][c] = "2"
                events.setdefault(end, {})[c] = "3"
    return events


def apply_repeats(events, src_map):
    """Copy the steps of a repeated section onto its later occurrences.

    This is what makes a chart feel authored. Sampling each chorus
    independently gives three musically identical sections three unrelated
    step patterns, which reads as having no patterns at all.
    """
    out = {r: dict(cols) for r, cols in events.items()}
    for start, source, length in structure.spans(src_map):
        lo, hi = start * ROWS_PER_MEASURE, (start + length) * ROWS_PER_MEASURE
        for r in [r for r in out if lo <= r < hi]:
            del out[r]
        shift = (start - source) * ROWS_PER_MEASURE
        src_lo, src_hi = source * ROWS_PER_MEASURE, (source + length) * ROWS_PER_MEASURE
        for r, cols in events.items():
            if src_lo <= r < src_hi:
                out[r + shift] = dict(cols)
    return out


def drop_inaudible(events, loud):
    """Re-apply the loudness gate after copying.

    apply_repeats writes notes at positions select() never looked at, so a
    section repeated near the end lands its copy in the fade-out. The gate
    has to be enforced again afterwards, not only during selection.
    """
    audible = np.where(loud > AUDIBLE_DB)[0]
    last = audible[-1] if len(audible) else len(loud)
    return {r: cols for r, cols in events.items()
            if r <= last and (r >= len(loud) or loud[r] >= SILENCE_DB)}


def drop_silenced(events, section_mult, start_row=0):
    """Clear anything the chart is meant to sit out: a zero-density section,
    or the lead-in before the song proper starts.

    select() already refuses both, but apply_repeats copies whole measure
    ranges and will cheerfully drop a chorus's steps into one. Same
    re-imposition as drop_inaudible, for the same reason.
    """
    silent = ({m for m, v in enumerate(section_mult) if v <= 0.0}
              if section_mult is not None else set())
    if not silent and start_row <= 0:
        return events
    return {r: cols for r, cols in events.items()
            if r >= start_row and r // ROWS_PER_MEASURE not in silent}


def fix_footing(events, tempo, tier, beam=32):
    """Re-walk the finished chart and repair anything that cannot be footed.

    place() enforces the foot model note by note, but apply_repeats splices
    whole measures in afterwards, so a copied block's opening notes now follow
    a foot state they were never sampled against. A run that alternated
    cleanly in the source can land somewhere that forces a crossover or a leg
    switch -- which is what a player feels as an impossible step even though
    every rule was honoured at the moment the notes were chosen.

    This subsumes the old jack pass: step_cost already refuses same-panel
    repeats at speed, so re-imposing the whole model covers those too.

    Columns are only rewritten where no footing at all survives, and then to
    the nearest panel that revives one, so the chart's shape survives.

    The search has to keep many foot states alive rather than commit to the
    cheapest one. Whether a run is footable almost always depends on which
    foot started it, and that is not visible until several notes later --
    a pass that picks greedily at each note diverges from the footing place()
    sampled, then "repairs" hundreds of notes that were never broken.
    """
    start = (0, 3, None, (), None, None)   # lf, rf, last, recent, pin, pin_col
    states, prev_t = {start: 0.0}, None

    for r in sorted(events):
        cols = events[r]
        t = tempo.t_of_beat(r / 12.0)
        limits = tempo_limits(tier, tempo.period_at_beat(r / 12.0))
        gap = t - prev_t if prev_t is not None else 1.0

        # A release frees the pinned foot before this row is stepped.
        freed = {}
        for (lf, rf, last, recent, pin, pin_col), c in states.items():
            if pin_col is not None and cols.get(pin_col) == "3":
                pin, pin_col = None, None
            k = (lf, rf, last, recent, pin, pin_col)
            freed[k] = min(c, freed.get(k, np.inf))
        states = freed

        steps = sorted(c for c, ch in cols.items() if ch in "12")
        if not steps:
            continue
        prev_t = t

        if len(steps) > 1:
            # Both feet land, so the stance is fully determined; nothing here
            # can be unfootable. Lower panel takes the left foot.
            a, b = steps[0], steps[-1]
            if PANELS[a][0] > PANELS[b][0]:
                a, b = b, a
            landed = {}
            for (_, _, _, recent, pin, pin_col), c in states.items():
                k = (a, b, None, (recent + (a, b))[-4:], pin, pin_col)
                landed[k] = min(c, landed.get(k, np.inf))
            states = _trim(landed, beam)
            continue

        col = steps[0]
        # A hold head cannot move: its release sits on the same column rows
        # later, and shifting one without the other strands both. Anything
        # else already on this row is a release, so those panels are taken.
        order = [col]
        if cols[col] == "1":
            order += sorted((p for p in range(4) if p != col and p not in cols),
                            key=lambda p: dist(col, p))
        for p in order:
            nxt = _advance(states, p, cols[col] == "2", gap, tier, limits)
            if nxt:
                if p != col:
                    cols[p] = cols.pop(col)
                states = _trim(nxt, beam)
                break
        else:
            # No panel works from any surviving stance -- only reachable when
            # a hold has both feet committed. Leave the note alone and reset
            # to a neutral stance so the rest of the chart is still judged.
            states = {start: 0.0}
    return events


def _advance(states, p, is_hold, gap, tier, limits):
    out = {}
    for (lf, rf, last, recent, pin, pin_col), cost in states.items():
        if pin is not None and p == pin_col:
            continue                  # that panel is being held down
        for foot in (LEFT, RIGHT):
            if pin == foot:
                continue
            c = step_cost(foot, p, lf, rf, last, recent, pin, gap, tier,
                          limits)
            if c is None:
                continue
            nlf = p if foot == LEFT else lf
            nrf = p if foot == RIGHT else rf
            npin = (foot, p) if is_hold else (pin, pin_col)
            k = (nlf, nrf, foot, (recent + (p,))[-4:]) + npin
            v = cost + c
            if k not in out or v < out[k]:
                out[k] = v
    return out


def _trim(states, beam):
    kept = sorted(states.items(), key=lambda kv: kv[1])[:beam]
    # Rebase so the running total cannot drift off into large floats over a
    # few thousand notes; only differences ever matter.
    base = kept[0][1]
    return {k: v - base for k, v in kept}


def fix_run_starts(events, tier, chain=6, min_run=3):
    """Re-impose on-beat run starts after copying.

    align_runs enforces this during selection, but apply_repeats splices whole
    measures in afterwards and drop_inaudible takes notes away, either of
    which can leave a run beginning between beats.

    Only trimming is available at this stage. Pulling the start back onto the
    beat would mean inventing a column, and a fabricated one lands without the
    foot model having looked at it -- possibly inside an open hold.
    """
    if tier.onbeat_bias <= 0:
        return events
    # Only rows the player actually steps on. A row holding nothing but a
    # release chains into the run as if it were a note, which both moves the
    # apparent start of the run and -- since a release must not be trimmed --
    # stops the trim before it reaches the real off-beat first step.
    rows = sorted(r for r, cols in events.items()
                  if any(ch in "12" for ch in cols.values()))
    drop = set()
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1] - rows[j] <= chain:
            j += 1
        run, k = rows[i:j + 1], 0
        # Never trim a row carrying a hold head or release: dropping either
        # end leaves the other stranded.
        while (len(run) - k >= min_run and run[k] % 12
               and all(ch == "1" for ch in events[run[k]].values())):
            drop.add(run[k])
            k += 1
        i = j + 1
    return {r: cols for r, cols in events.items() if r not in drop}


def cap_chains(events, tier, quarter=12):
    """Re-impose the run-length cap after copying.

    cap_runs applies it during selection; apply_repeats then splices whole
    measures in, and a copied measure that opens on an 8th landing right after
    one that ended on an 8th joins two capped runs into one that is not.

    As in fix_run_starts, only a plain single step may be dropped -- taking a
    hold end strands the other, and taking a jump would silently undo the
    phrase ending that put it there.
    """
    if not tier.max_chain:
        return events
    rows = sorted(r for r, cols in events.items()
                  if any(ch in "12" for ch in cols.values()))
    droppable = {r for r in rows
                 if len(events[r]) == 1 and "1" in events[r].values()}
    drop = set()
    for chain in _split_chains(rows, quarter):
        if len(chain) > tier.max_chain:
            kept = set(_thin_chain(chain, tier.max_chain))
            drop |= {r for r in chain if r not in kept} & droppable
    return {r: cols for r, cols in events.items() if r not in drop}


def sanitise_holds(events):
    """Repair holds broken by copying.

    A copied section can carry in a hold head whose release sat outside the
    copied range, or land a step on top of a hold that was already open.
    Rather than reason about every boundary case, fix it after the fact:
    demote unmatched heads to plain steps and drop orphaned releases.
    """
    open_at = {}
    for r in sorted(events):
        for c, ch in sorted(events[r].items()):
            if ch == "2":
                if c in open_at:
                    events[open_at[c]][c] = "1"
                open_at[c] = r
            elif ch == "3":
                if c in open_at:
                    del open_at[c]
                else:
                    del events[r][c]
            elif ch == "1" and c in open_at:
                events[open_at[c]][c] = "1"
                del open_at[c]
    for c, r in open_at.items():
        events[r][c] = "1"
    return {r: cols for r, cols in events.items() if cols}


def emphasise_endings(events, tempo, tier, loud=None, seed=0):
    """Mark the end of a phrase with a hold or a jump.

    Real charts do this and this one did not: against 450 DDR charts a note
    followed by four beats of rest is a hold 63% of the time and a jump 33%,
    where these charts emphasised 3% of them. See ENDING_RATES.

    This is the one place where adding a hold or a jump is safe by
    construction. Everywhere else a hold pins a foot while the other covers
    whatever runs underneath, and a jump lands both feet in front of the next
    note -- which is what tier.holds, hold_gap and jump_rest all guard
    against. At a phrase ending the rest supplies that clearance by
    definition: nothing sits under the hold, nothing crowds the jump landing.
    """
    if tier.ending_scale <= 0:
        return events
    rng = np.random.default_rng(seed + 977)
    rows = sorted(events)
    steps = [r for r in rows if any(ch in "12" for ch in events[r].values())]
    nxt = dict(zip(steps, steps[1:]))
    # A jump needs at least the clearance the tier would demand anywhere else,
    # or it lands as a crowded jump under a different name.

    open_cols = set()
    for r in rows:
        cols = events[r]
        for c, ch in cols.items():
            if ch == "2":
                open_cols.add(c)
            elif ch == "3":
                open_cols.discard(c)
        if r not in nxt:
            continue
        # Nothing doing while a hold is open. A jump needs both feet and one
        # of them is pinned, so it cannot be danced at all; a second hold pins
        # the other foot too. place() has always guarded this and this pass
        # did not -- it only refused to land *on* the held panel, which put 22
        # impossible rows across the pack.
        if open_cols:
            continue
        singles = [c for c, ch in cols.items() if ch == "1"]
        if len(singles) != 1 or len(cols) != 1:
            continue                      # already a jump, a hold, a release
        col = singles[0]
        rest_rows = nxt[r] - r
        rest_beats = rest_rows / 12.0
        # Beats times the local period, not a difference of two absolute
        # times: the product is what the constant-tempo code computed, and
        # this feeds a threshold test whose result steers the sampler.
        rest_secs = rest_beats * tempo.period_at_beat(r / 12.0)
        jump_clear = max(tier.jump_rest * tempo.period_at_beat(r / 12.0),
                         tier.jump_rest_secs, 0.30)
        rate = next(((pj, ph) for th, pj, ph in ENDING_RATES
                     if rest_beats >= th), None)
        if rate is None:
            continue
        pj, ph = (x * tier.ending_scale for x in rate)
        u = rng.random()

        if u < ph and tier.holds > 0:
            # Run the hold to just short of the next note, and no longer than
            # four beats -- past that it stops reading as an accent. Half a
            # beat is the floor: most phrase endings here are followed by a
            # single beat of rest, which is exactly where DDR puts its short
            # holds, and a one-beat minimum rejected 86% of the candidates.
            # Same rule as assign_holds: land the release on the tier's grid.
            step = tier.step_rows
            length = min(((rest_rows - 1) // step) * step, 48)
            end = r + length
            # Do not hold into silence. The release has to land while the
            # music is still going, or the player is left standing on a panel
            # waiting out a gap -- which is the one way a phrase-ending hold
            # can read as a mistake.
            singing = (loud is None or end >= len(loud)
                       or loud[end] >= AUDIBLE_DB)
            free = col not in events.get(end, {})
            if length >= 6 and singing and free:
                events[r][col] = "2"
                events.setdefault(end, {})[col] = "3"
                continue
        # On a beat, like every other jump. place() only ever considers rows
        # with r % 12 == 0; this pass did not, so a phrase ending on an 8th
        # could turn into an off-beat jump -- which reads as a mistake even
        # when it is perfectly footable.
        if (u < ph + pj and tier.jumps > 0 and rest_secs >= jump_clear
                and r % 12 == 0):
            free = [p for p in range(4)
                    if p != col and p not in open_cols and p not in cols]
            if free:
                events[r][int(rng.choice(free))] = "1"
    return events


def space_jumps(events, tempo, tier):
    """Give every jump room to be arrived at.

    place() clears the ground *after* a jump (jump_rest) and nothing cleared
    the approach, so a step an 8th before a jump was allowed everywhere --
    40% of Medium jumps across the pack, some 163ms apart. emphasise_endings
    made it worse by adding jumps chosen purely on the rest that follows.

    What matters is whether a foot is already on one of the two panels. If
    the preceding note shares a panel with the jump, one foot stays put and
    only the other travels, which is comfortable; if it shares nothing, both
    feet must arrive at once and the gap has to be a real one. A hold release
    counts as a foot standing there, which is why a release into a jump 94ms
    later was getting through.
    """
    rows = sorted(events)
    # Rows a foot is standing on: a step, a hold head, or a hold release.
    held = [r for r in rows
            if any(ch in "123" for ch in events[r].values())]
    prev_of = dict(zip(held[1:], held))
    for r in held:
        cols = events[r]
        jump = sorted(c for c, ch in cols.items() if ch in "12")
        if len(jump) < 2 or r not in prev_of:
            continue
        p = prev_of[r]
        gap = tempo.t_of_beat(r / 12.0) - tempo.t_of_beat(p / 12.0)
        clear = max(tier.jump_rest * tempo.period_at_beat(r / 12.0),
                    tier.jump_rest_secs)
        standing = {c for c, ch in events[p].items() if ch in "123"}
        if set(jump) & standing:
            continue                     # a foot is already on one panel
        if gap >= clear:
            continue
        # Both feet would have to arrive together and there is no time.
        # Demote rather than delete: keep the panel nearest what was just
        # stepped, so the remaining note is the one the player was moving to.
        anchor = min(standing) if standing else jump[0]
        keep = min(jump, key=lambda c: dist(anchor, c))
        for c in jump:
            if c != keep:
                del cols[c]
    return {r: c for r, c in events.items() if c}


def to_measures(events, measures):
    """Render events into .ssc measure blocks at minimal valid resolution."""
    per_measure = {}
    for r, cols in events.items():
        m, off = divmod(r, ROWS_PER_MEASURE)
        per_measure.setdefault(m, {})[off] = cols

    out = []
    for m in range(measures):
        notes = per_measure.get(m, {})
        res = 4
        for cand in VALID_ROWS:
            if all(off % (ROWS_PER_MEASURE // cand) == 0 for off in notes):
                res = cand
                break
        step = ROWS_PER_MEASURE // res
        lines = []
        for i in range(res):
            cols = notes.get(i * step, {})
            lines.append("".join(cols.get(c, "0") for c in range(4)))
        out.append("\n".join(lines))
    return "\n,\n".join(out)


def measure_chart(notes, tempo):
    """Feature-extract a rendered chart exactly as corpus.py does.

    Reading the chart back rather than reusing the numbers from generation
    guarantees the features fed to the meter model are computed the same way
    as the ones it was trained on. Definitions drifting apart here would
    silently poison the rating.
    """
    events = corpus.chart_events(notes, tempo.t_of_beat)
    return corpus.features(events, 0)


def scaled_tiers(scale, max_chain=None, density=None):
    """Tier copies with their note grids coarsened or refined.

    A tier's step_rows is a subdivision of the beat, so it assumes the song is
    charted at the tempo a listener counts. When a song is written at twice
    that -- because the felt pulse is half the notated one -- every tier lands
    twice as many notes for the same music. Scaling the grid alongside the
    tempo keeps the chart identical and only changes how it is notated: the
    same steps, at the same moments, coloured as quarters instead of 8ths.

    `max_chain` overrides every tier's run-length limit for one song. A few
    tracks carry continuous 8ths where the rest of the library does not, and
    they come out dense enough to be unpleasant while the default leaves the
    other songs where they should be. Applied to the tiers that already cap
    at all, so it cannot start capping Beginner or Challenge by surprise.

    `density` scales every tier's note budget for one song. It is the only
    thing that moves the *share* of 8ths: a measure holds four quarters, so
    any budget above that has nowhere to go but between the beats, and no
    amount of on-beat bias can put it back. At 123 BPM, Medium's 3.4 nps
    needs about six notes a bar and so cannot help but run a third of them
    off the beat. max_chain cannot substitute -- it governs how long a run
    is, not how many notes there are, and its useful settings are far apart
    (a cap of 2 strips the off-beats out entirely at 6% 8ths, 3 lands at
    33%, with nothing in between).

    Copies, not the shared TIERS: those carry per-song state already and
    mutating them would leak one song's settings into the next.
    """
    if scale == 1.0 and max_chain is None and density is None:
        return TIERS
    out = []
    for t in TIERS:
        c = copy.copy(t)
        c.step_rows = max(1, int(round(t.step_rows * scale)))
        if t.burst_rows:
            c.burst_rows = max(1, int(round(t.burst_rows * scale)))
        if max_chain is not None and t.max_chain:
            c.max_chain = max_chain
        if density is not None:
            c.nps = t.nps * density
        out.append(c)
    return out


def generate(y, tempo, duration, sustains=(), sections=None, head=0.0,
             starts_at=None, grid_scale=1.0, max_chain=None,
             density=None, seed=0, on_tier=None):  # noqa: C901
    """Build every difficulty for one song.

    `starts_at` is the moment the song proper begins, on the source timeline;
    nothing is charted before it. Distinct from the loudness gate, which only
    knows about silence -- a label sting or a spoken intro is perfectly loud
    and still has nothing to step to.
    """
    grid = build_grid(y, tempo, duration)
    act = activity(grid)
    src_map, _ = structure.analyse(y, tempo, grid["measures"])
    loud_per_measure = grid["loudness"].reshape(
        grid["measures"], ROWS_PER_MEASURE).max(axis=1)
    if sections:
        sections = structure.resolve(sections, y, tempo,
                                     grid["measures"], head)
        section_mult, section_list = structure.explicit(
            sections, tempo, grid["measures"], head)
    else:
        section_mult, section_list = structure.sections(
            y, tempo, grid["measures"], loud_per_measure, act)
    # Row rather than measure precision: a measure runs a couple of seconds,
    # which is long enough to leave notes inside a five-second label sting.
    start_row = 0
    if starts_at is not None:
        start_row = max(0, int(np.ceil(
            tempo.beat_of_t(starts_at - head) * (ROWS_PER_MEASURE / 4))))
    bounds = set()
    for start, source, length in structure.spans(src_map):
        for m in (start, start + length, source, source + length):
            bounds.add(m * ROWS_PER_MEASURE)
    charts = []
    tiers = scaled_tiers(grid_scale, max_chain, density)
    for i, tier in enumerate(tiers):
        # Charting is the longest stage after the video, and it is the one a
        # caller can report meaningfully -- five difficulties, in order.
        if on_tier is not None:
            on_tier(i, len(tiers), tier.name)
        rows = select(grid, tier, act, section_mult, start_row, src_map)
        path = place(rows, grid["times"], grid, tier,
                     sustains=sustains, bounds=bounds, seed=seed)
        assert len(path) == len(rows), f"{tier.name}: {len(path)} != {len(rows)}"
        events = to_events(rows, path, grid["measures"])
        events = apply_repeats(events, src_map)
        events = drop_silenced(drop_inaudible(events, grid["loudness"]),
                               section_mult, start_row)
        # sanitise_holds last of the three: either gate can strip a hold's
        # release and leave its head open.
        events = sanitise_holds(events)
        # Take notes away first, then repair the footing around what is left.
        # Order matters more than it looks: removing one note flips which foot
        # leads every note after it, so a run that alternated cleanly can come
        # out of a trim needing a crossover. Running the repair last means it
        # sees the notes the player will actually see.
        # cap_chains before fix_run_starts, and both before fix_footing.
        # Breaking a chain is supposed to leave each piece starting on a beat,
        # but it can only drop a plain step -- a hold end or a jump has to
        # stay -- so when the note it wanted is not droppable the remainder
        # can begin between beats. Running the alignment pass afterwards
        # cleans that up; the other way round left 7 off-beat runs on one
        # Hard chart.
        events = cap_chains(events, tier)
        events = fix_run_starts(events, tier)
        events = fix_footing(events, tempo, tier)
        # Last, so nothing downstream undoes it: fix_footing would see the new
        # jump as a stance to foot around, and fix_run_starts counts a hold
        # release as part of a run.
        events = emphasise_endings(events, tempo, tier,
                                   grid["loudness"], seed)
        # After emphasise_endings, which adds jumps of its own.
        events = space_jumps(events, tempo, tier)
        notes = to_measures(events, grid["measures"])
        # Only heads count as notes; "3" is a hold release, not something the
        # player steps on.
        counts = np.array([sum(1 for ch in cols.values() if ch in "12")
                           for cols in events.values()])

        feats = measure_chart(notes, tempo)
        tier.meter = corpus.predict_meter(feats) if feats else 1

        stats = {"notes": int(counts.sum()),
                 "jumps": int((counts > 1).sum()),
                 # Count what survived to the file, not what was assigned:
                 # sanitise_holds can demote a hold back to a plain step.
                 "holds": sum(1 for cols in events.values()
                              for ch in cols.values() if ch == "2"),
                 "nps": feats["nps"] if feats else 0.0,
                 "peak_nps": feats["peak_nps"] if feats else 0.0}
        charts.append((tier, notes, stats))

    # Density alone can rate two adjacent tiers the same -- at slow tempos an
    # 8ths-capped Hard lands on top of Medium. Ratings must stay ordered.
    for i in range(1, len(charts)):
        prev, cur = charts[i - 1][0], charts[i][0]
        cur.meter = max(cur.meter, prev.meter + 1)
    grid["sections"] = section_list
    grid["sections_spec"] = sections          # resolved to times, if given
    grid["starts_at"] = starts_at
    return grid, charts
