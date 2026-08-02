#!/usr/bin/env python3
"""Note selection and foot-aware placement.

Two stages. First pick *when* to step: score every grid slot by onset energy
and take the most salient ones, with a per-measure budget driven by local
rhythmic activity. Then pick *where*: a beam search over foot positions that
keeps the feet alternating and the body facing forward.

The placement model is the part AutoStepper lacks -- it chooses columns with
rand.nextInt(4), which is why its output double-steps constantly.
"""
import numpy as np
from analyze import onset_envelope, FPS, FRAME_OFFSET, SR
from bands import band_envelopes

# Below this (relative to the song's loudest point) there is nothing to step
# on -- lead-in silence, fades, the gap after the last chord.
SILENCE_DB = -38.0

ROWS_PER_MEASURE = 48          # 12 per beat: supports both 16ths and 12ths
VALID_ROWS = (4, 8, 12, 16, 24, 32, 48)

# Pad geometry, for movement cost and crossover detection.
PANELS = {0: (0.0, 1.0), 1: (1.0, 0.0), 2: (1.0, 2.0), 3: (2.0, 1.0)}  # L D U R
LEFT, RIGHT = 0, 1


class Difficulty:
    def __init__(self, name, meter, step_rows, nps, jumps, jump_gap, crossovers,
                 holds=0.0, hold_rate=0.03):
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


TIERS = [
    Difficulty("Beginner",  1, 12, 1.2, 0.000, 0.0, np.inf, 0.0, 0.000),
    # Easy needs 8ths: at slower tempos a 4ths-only chart hits the same
    # density ceiling as Beginner and the two become indistinguishable.
    Difficulty("Easy",      3,  6, 2.0, 0.000, 0.0, np.inf, 2.0, 0.020),
    Difficulty("Medium",    5,  6, 3.4, 0.015, 2.4, np.inf, 3.0, 0.030),
    Difficulty("Hard",      8,  6, 5.2, 0.035, 1.6, 14.0,   4.0, 0.040),
    Difficulty("Challenge", 11, 3, 8.0, 0.060, 1.0,  7.0,   6.0, 0.050),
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


def build_grid(y, bpm, beat0, duration):
    """Score every 48th-note slot by onset energy, per band."""
    total = onset_envelope(y)
    bands = band_envelopes(y)
    period = 60.0 / bpm
    measures = max(1, int(((duration - beat0) / period) // 4))

    rows = np.arange(measures * ROWS_PER_MEASURE)
    times = beat0 + (rows / (ROWS_PER_MEASURE / 4)) * period

    return {
        "measures": measures, "rows": rows, "times": times,
        "salience": env_at(total, times),
        "low": env_at(bands["low (kick)"], times),
        "mid": env_at(bands["mid (snare)"], times),
        "loudness": loudness_db(y, times),
        "period": period,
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


def select(grid, tier, act):
    """Choose which rows get a note, measure by measure."""
    measures, period = grid["measures"], grid["period"]
    sal = grid["salience"]
    measure_seconds = 4 * period

    # A measure's budget scales with local activity, floored so quiet
    # sections still get a sparse pulse rather than nothing.
    budget = (0.45 + 0.55 * act) * tier.nps * measure_seconds

    loud = grid["loudness"]

    chosen = []
    for m in range(measures):
        base = m * ROWS_PER_MEASURE
        if loud[base:base + ROWS_PER_MEASURE].max() < SILENCE_DB:
            continue
        rows = [r for r in range(0, ROWS_PER_MEASURE, tier.step_rows)]
        scored = sorted(rows, key=lambda r: -sal[base + r])
        n = int(round(budget[m]))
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
            if loud[base + r] < SILENCE_DB:
                continue
            if sal[base + r] <= 0.0 and r != 0:
                continue
            keep.append(r)
        for r in sorted(keep):
            chosen.append(base + r)
    return chosen


def is_crossover(lf, rf):
    return PANELS[lf][0] > PANELS[rf][0]


def dist(a, b):
    ax, ay = PANELS[a]
    bx, by = PANELS[b]
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def assign_holds(rows, times, sustains, tier, period, jump_rows):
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
        if abs(times[cand] - t) > period * 0.25 or cand in jump_rows:
            continue
        length = int(round(beats * 12))
        during = sum(1 for r in rowset if cand < r < cand + length)
        if during > tier.holds:
            continue
        # Keep holds apart; back to back they stop reading as accents.
        if any(abs(cand - o) < max(length, L) + 48 for o, L in out.items()):
            continue
        # End the hold a grid row early so the foot can reach the next note.
        out[cand] = max(12, length - 3)
    return out


def place(rows, times, grid, tier, sustains=(), beam=24, seed=0):
    """Beam search over foot positions. Returns per-row panels and hold lengths."""
    rng = np.random.default_rng(seed)
    low, mid = grid["low"], grid["mid"]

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
                           grid["period"], jump_rows)

    # state: (lf, rf, last_foot, recent_panels) -> (cost, path)
    #
    # `recent` is what stops the search collapsing onto "left foot parks on L,
    # right foot parks on R". That costs zero movement and never repeats a
    # panel between *consecutive* notes, so without a variety term it is the
    # global optimum -- and it is a chart with no up or down arrows in it.
    # state: (lf, rf, last_foot, recent, pinned_foot, pinned_until_row)
    states = {(0, 3, None, (), None, -1): (0.0, ())}

    for i, r in enumerate(rows):
        gap = times[r] - times[rows[i - 1]] if i else 1.0
        hold_len = hold_at.get(r)
        nxt = {}

        for (lf, rf, last, recent, pin, until), (cost, path) in states.items():
            if pin is not None and r >= until:
                pin, until = None, -1

            if r in jump_rows and pin is None:
                for a in range(4):
                    for b in range(a + 1, 4):
                        if is_crossover(a, b):
                            continue
                        c = cost + 0.5 * (dist(lf, a) + dist(rf, b))
                        key = (a, b, None, (recent + (a, b))[-4:], None, -1)
                        if key not in nxt or c < nxt[key][0]:
                            nxt[key] = (c, path + (((a, b), None),))
                continue

            for foot in (LEFT, RIGHT):
                # A pinned foot cannot step, and cannot start another hold.
                if pin == foot:
                    continue
                if hold_len and pin is not None:
                    continue
                here = lf if foot == LEFT else rf
                other = rf if foot == LEFT else lf
                for p in range(4):
                    if pin is not None and p == other:
                        continue          # that panel is being held down
                    c = cost
                    # Same foot twice is a double-step. Time to reset makes it
                    # survivable, never free -- a chart that alternates cleanly
                    # is always constructible when columns are ours to choose.
                    # While a foot is pinned the other has no choice, so the
                    # penalty would be charging for something forced.
                    if last == foot and pin is None:
                        c += 12.0 if gap < 0.25 else \
                             8.0 if gap < 0.50 else \
                             4.0 if gap < 1.00 else 1.5
                    # This foot is already standing here.
                    if p == here:
                        c += 2.5 if gap >= 0.25 else 5.0
                    if recent and recent[-1] == p:
                        c += 1.5 if gap >= 0.25 else 4.0
                    if p == other and pin is None:
                        c += 2.0
                    nlf = p if foot == LEFT else lf
                    nrf = p if foot == RIGHT else rf
                    if is_crossover(nlf, nrf):
                        if not np.isfinite(tier.crossovers):
                            continue
                        c += tier.crossovers
                    # Movement is mild: it is what creates variety, so it must
                    # not outweigh the terms pushing the feet around the pad.
                    c += dist(here, p) * (0.5 if gap >= 0.2 else 1.8)
                    # Spread the load across all four panels.
                    c += 0.9 * recent.count(p)
                    npin, nuntil = (foot, r + hold_len) if hold_len else (pin, until)
                    key = (nlf, nrf, foot, (recent + (p,))[-4:], npin, nuntil)
                    if key not in nxt or c < nxt[key][0]:
                        nxt[key] = (c, path + (((p,), hold_len),))

        if nxt:
            states = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:beam])

    if not states:
        return []
    return min(states.values(), key=lambda v: v[0])[1]


def to_events(rows, path, measures):
    """Flatten the search path into row -> {column: note character}."""
    total = measures * ROWS_PER_MEASURE
    events = {}
    for r, (panels, hold_len) in zip(rows, path):
        for c in panels:
            events.setdefault(r, {})[c] = "1"
        if hold_len:
            c = panels[0]
            end = r + hold_len
            if end < total:
                events[r][c] = "2"
                events.setdefault(end, {})[c] = "3"
    return events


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


def estimate_meter(avg_nps, peak_nps):
    """Rough block rating from density. An estimate, not a substitute for
    playing it -- calibrated against the tier targets, within a point or two."""
    return int(np.clip(round(0.8 * peak_nps + 0.6 * avg_nps - 1.0), 1, 13))


def generate(y, bpm, beat0, duration, sustains=(), seed=0):
    """Build every difficulty for one song."""
    grid = build_grid(y, bpm, beat0, duration)
    act = activity(grid)
    charts = []
    for tier in TIERS:
        rows = select(grid, tier, act)
        path = place(rows, grid["times"], grid, tier,
                     sustains=sustains, seed=seed)
        assert len(path) == len(rows), f"{tier.name}: {len(path)} != {len(rows)}"
        events = to_events(rows, path, grid["measures"])
        notes = to_measures(events, grid["measures"])
        span = duration - beat0

        times = np.array([grid["times"][r] for r in rows])
        counts = np.array([len(p) for p, _ in path])
        peak = max((counts[(times >= t) & (times < t + 4.0)].sum() / 4.0
                    for t in times), default=0.0)
        avg = counts.sum() / span
        tier.meter = estimate_meter(avg, peak)

        stats = {"notes": int(counts.sum()),
                 "jumps": int((counts > 1).sum()),
                 "holds": sum(1 for _, h in path if h),
                 "nps": avg, "peak_nps": peak}
        charts.append((tier, notes, stats))

    # Density alone can rate two adjacent tiers the same -- at slow tempos an
    # 8ths-capped Hard lands on top of Medium. Ratings must stay ordered.
    for i in range(1, len(charts)):
        prev, cur = charts[i - 1][0], charts[i][0]
        cur.meter = max(cur.meter, prev.meter + 1)
    return grid, charts
