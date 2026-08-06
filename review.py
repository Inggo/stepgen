#!/usr/bin/env python3
"""Parse a generated .ssc back and audit it.

Deliberately independent of chart.py: it re-reads the file from disk and
re-derives footing from scratch, so a bug in the generator cannot hide here.
"""
import re, sys
import numpy as np
from tempo import Tempo

PANELS = {0: (0.0, 1.0), 1: (1.0, 0.0), 2: (1.0, 2.0), 3: (2.0, 1.0)}
NAMES = "LDUR"
VALID_ROWS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 192)


# A double-step slower than this is a step; faster than this it is a leg
# switch mid-stream, which is a Challenge technique on a pad and free on a
# keyboard. Counting the two together hid exactly the patterns that hurt.
FAST_DOUBLE = 0.35


def foot_chart(events, held=None, beam=64):
    """Best-effort footing for a fixed sequence of rows.

    Returns (double_steps, fast_double_steps, crossovers) for the most
    playable assignment found.

    A leg switch inside a stream is priced far above everything else on
    purpose. The question this answers is "can a player get through this?",
    and on a pad crossing over is a technique while switching legs mid-run at
    8th speed is a stumble -- so a search that treats them as comparable
    reports switches in passages that foot perfectly well without them.

    Jumps have to stay in the sequence even though nothing about them can be
    unfootable. Skipping them makes the two singles either side look
    consecutive, which forces an alternation across a row where both feet
    actually landed and either one is free to lead out.

    `held` gives the columns under an open hold at each row. A foot standing
    on one cannot move, so everything underneath is the free foot's alone --
    counting that as double-stepping would report the chart's holds as
    impossible steps when they are the whole point of a hold.
    """
    if not events:
        return 0, 0, 0
    held = held or [frozenset()] * len(events)
    # state: (lf, rf, last_foot) -> (cost, doubles, fast doubles, crossings)
    states = {(0, 3, None): (0.0, 0, 0, 0)}
    prev_t = events[0][0]

    for (t, panels), down in zip(events, held):
        gap = t - prev_t
        prev_t = t
        nxt = {}
        if len(panels) > 1:
            a, b = panels[0], panels[-1]
            if PANELS[a][0] > PANELS[b][0]:
                a, b = b, a
            for (_, _, _), v in states.items():
                key = (a, b, None)
                if key not in nxt or v[0] < nxt[key][0]:
                    nxt[key] = v
            states = nxt
            continue
        p = panels[0]
        for (lf, rf, last), (cost, dbl, fast, x) in states.items():
            # Which feet are committed to a hold, if any. A state with nobody
            # on a held panel cannot have produced this chart.
            pinned = {f for f, at in ((0, lf), (1, rf)) if at in down}
            if down and not pinned:
                continue
            for foot in (0, 1):
                if foot in pinned or p in down:
                    continue
                nlf = p if foot == 0 else lf
                nrf = p if foot == 1 else rf
                # Repeating a foot is forced, not chosen, while the other is
                # pinned, so it is neither charged nor counted.
                again = last == foot and not pinned
                # Same foot on the same arrow is a jack, not a leg switch.
                # The lead foot does not change, so there is nothing to
                # stumble over -- counting it here reported deliberate jacks
                # as impossible steps once the generator started writing them.
                jack = again and p == (lf if foot == 0 else rf)
                d = dbl + (1 if again and not jack else 0)
                f = fast + (1 if again and not jack and gap < FAST_DOUBLE else 0)
                cross = PANELS[nlf][0] > PANELS[nrf][0]
                xx = x + (1 if cross else 0)
                c = cost
                if again and not jack:
                    c += 50.0 if gap < FAST_DOUBLE else \
                         10.0 if gap < 0.5 else 3.0
                elif jack:
                    c += 1.0
                if nlf == nrf:
                    # Both feet parked on one arrow. Nothing forbids it, but a
                    # player jacks with one foot and leaves the other where it
                    # is -- and left free this stance was how the search
                    # dodged the double-step charge on every jack, hiding the
                    # thing the count exists to find.
                    c += 6.0
                if cross:
                    c += 4.0
                key = (nlf, nrf, foot)
                if key not in nxt or c < nxt[key][0]:
                    nxt[key] = (c, d, f, xx)
        # A row with no legal successor is already reported as a structural
        # problem; carry the stance forward rather than losing the walk.
        if nxt:
            states = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:beam])

    _, d, f, x = min(states.values(), key=lambda v: v[0])
    return d, f, x


def run_starts(events, tempo):
    """(runs, off-beat starts) for maximal chains of 8th-or-faster notes.

    A run beginning between beats leaves the player nothing to sync the first
    step against; the pulse only shows up one note later.
    """
    runs = offbeat = 0
    i = 0
    while i < len(events):
        j = i
        while (j + 1 < len(events) and events[j + 1][0] - events[j][0]
               <= tempo.period_at_beat(events[j][2]) / 2 + 1e-6):
            j += 1
        if j - i + 1 >= 3:
            runs += 1
            # Beats are exact multiples in a generated chart; allow a hair of
            # float slack for the ones read back from an arbitrary divisor.
            if abs(events[i][2] - round(events[i][2])) > 1e-6:
                offbeat += 1
        i = j + 1
    return runs, offbeat


def hold_pressure(events, spans):
    """Fastest gap between notes while a foot is pinned by a hold, in seconds.

    Everything inside a hold is danced on the free foot alone, so this is the
    number that decides whether a hold section is playable on a pad.
    """
    worst = None
    for head, release in spans:
        inside = [t for t, _, _ in events if head <= t <= release]
        for a, b in zip(inside, inside[1:]):
            if worst is None or b - a < worst:
                worst = b - a
    return worst


def parse(path):
    txt = open(path, encoding="utf-8").read().replace("\r", "")
    offset = float(re.search(r"#OFFSET:(-?[\d.]+);", txt).group(1))
    # A tempo map, or one segment. Read through Tempo rather than a regex for
    # a single entry, or a song that drifts cannot be audited at all.
    tempo = Tempo.parse_header(-offset + 0.008,
                               re.search(r"#BPMS:([^;]*);", txt).group(1))

    charts = []
    for block in txt.split("#NOTEDATA:;")[1:]:
        diff = re.search(r"#DIFFICULTY:(\w+);", block).group(1)
        meter = int(re.search(r"#METER:(\d+);", block).group(1))
        body = block.split("#NOTES:")[1].split(";")[0]
        measures = [[l.strip() for l in m.strip().split("\n") if l.strip()]
                    for m in body.split(",")]
        charts.append((diff, meter, measures))
    return tempo, offset, charts


def audit(tempo, offset, diff, meter, measures):
    problems = []

    events = []   # (time, [panels], beat)
    pinned_at = []          # columns under an open hold, per event
    open_hold = {}          # column -> beat where its head sits
    hold_spans = []         # (head time, release time), in seconds
    nholds = 0
    for mi, lines in enumerate(measures):
        n = len(lines)
        if n not in VALID_ROWS:
            problems.append(f"measure {mi}: {n} rows (not a valid quantisation)")
        for li, line in enumerate(lines):
            if len(line) != 4 or any(c not in "0123M" for c in line):
                problems.append(f"measure {mi} row {li}: bad line {line!r}")
                continue
            beat = mi * 4 + 4 * li / n
            # Releases first, then the snapshot of what is still pinned during
            # this row, then heads: a hold's own head row is a normal step,
            # and its foot is only committed from the row after.
            for c, v in enumerate(line):
                if v == "3":
                    if c not in open_hold:
                        problems.append(
                            f"beat {beat:.2f} col {NAMES[c]}: hold end with no head")
                    else:
                        hold_spans.append((tempo.t_of_beat(open_hold[c]),
                                           tempo.t_of_beat(beat)))
                        del open_hold[c]
            down = frozenset(open_hold)
            for c, v in enumerate(line):
                if v == "2":
                    if c in open_hold:
                        problems.append(
                            f"beat {beat:.2f} col {NAMES[c]}: hold opened while "
                            f"one from beat {open_hold[c]:.2f} is still open")
                    open_hold[c] = beat
                    nholds += 1
                elif v == "1" and c in open_hold:
                    problems.append(
                        f"beat {beat:.2f} col {NAMES[c]}: step inside an open hold")
            # A jump while a foot is pinned cannot be danced: the free foot
            # would have to cover two panels at once. This went unreported
            # until it appeared 22 times in one build.
            if down and sum(1 for v in line if v in "12") > 1:
                problems.append(
                    f"beat {beat:.2f}: jump while a hold is open on "
                    f"{','.join(NAMES[c] for c in sorted(down))}")
            panels = [c for c, v in enumerate(line) if v in "12"]
            if panels:
                events.append((tempo.t_of_beat(beat), panels, beat))
                pinned_at.append(down)
    for c, b in open_hold.items():
        problems.append(f"col {NAMES[c]}: hold from beat {b:.2f} never ends")

    if not events:
        return {"diff": diff, "meter": meter, "notes": 0, "problems": problems}

    times = np.array([t for t, _, _ in events])
    counts = np.array([len(p) for _, p, _ in events])
    span = times[-1] - times[0]

    # Peak density over any 4-second window.
    peak = 0.0
    for t in times:
        peak = max(peak, counts[(times >= t) & (times < t + 4.0)].sum() / 4.0)

    # Jacks: consecutive single notes on the same panel. These force the same
    # foot twice, and are the signature failure of random column choice.
    # A same-panel repeat only forces the same foot when it comes faster than
    # a quarter note; at quarter spacing there is time to alternate onto it.
    # A fixed window would count harmless quarters as jacks at 138 BPM and
    # miss real ones at 90.
    singles = [(t, p[0]) for t, p, _ in events if len(p) == 1]
    sbeats = [b for _, p, b in events if len(p) == 1]
    jacks = sum(1 for i in range(1, len(singles))
                if singles[i][1] == singles[i - 1][1]
                and singles[i][0] - singles[i - 1][0]
                < 0.75 * tempo.period_at_beat(sbeats[i]))

    # Foot the chart the way a player would: search for the assignment that
    # minimises double-steps first, crossovers second. Strict alternation
    # would overstate crossovers by refusing the double-steps a player
    # would actually take.
    best_d, best_fast, best_x = foot_chart([(t, p) for t, p, _ in events],
                                           pinned_at)
    nruns, offbeat_runs = run_starts(events, tempo)
    pressure = hold_pressure(events, hold_spans)

    # Panel balance. A chart can be perfectly comfortable and still be junk if
    # it only ever uses two of the four arrows, so measure that directly.
    use = np.zeros(4)
    for _, p, _ in events:
        for c in p:
            use[c] += 1
    panel_use = 100.0 * use / max(1, use.sum())
    balance = panel_use.min() / max(1e-9, panel_use.max())

    # How surprising this chart's arrow sequence is to a model trained on
    # hand-made charts. Lower means more idiomatic. Panel balance can look
    # perfect while the sequence is still nothing a human would write, so
    # this measures the thing balance cannot see.
    # Steps crowding a jump landing. You come off a jump on two feet, so the
    # next note always means lunging a foot somewhere neither is standing --
    # the thing most likely to hurt someone on a lower difficulty.
    # Measured in milliseconds, not beats: the risk is how long a foot has to
    # move, which does not change with tempo. A beats-based threshold calls
    # the same pattern safe at 90 BPM and dangerous at 198.
    tight = 0
    for k in range(1, len(events)):
        if len(events[k - 1][1]) > 1 and events[k][0] - events[k - 1][0] < 0.30:
            tight += 1
    njumps = sum(1 for _, p, _ in events if len(p) > 1)

    idiom = None
    try:
        import corpus
        ng = corpus.get_ngram_model()
        seq = [p[0] for _, p, _ in events if len(p) == 1]
        if len(seq) > 20:
            idiom = float(np.mean([-ng(seq[max(0, i - 3):i])[seq[i]]
                                   for i in range(1, len(seq))]))
    except Exception:
        pass

    quant = {}
    for lines in measures:
        n = len(lines)
        if any(l != "0000" for l in lines):
            quant[n] = quant.get(n, 0) + 1

    return {
        "diff": diff, "meter": meter, "notes": int(counts.sum()),
        "jumps": int((counts > 1).sum()), "holds": nholds,
        "nps": counts.sum() / span,
        "peak_nps": peak, "jacks": jacks,
        "jack_pct": 100.0 * jacks / max(1, len(singles)),
        "dbl_pct": 100.0 * best_d / max(1, len(singles)),
        "fast_dbl": best_fast,
        "cross_pct": 100.0 * best_x / max(1, len(singles)),
        "panels": panel_use, "balance": balance, "idiom": idiom,
        "tight_jumps": tight, "njumps": njumps,
        "runs": nruns, "offbeat_runs": offbeat_runs,
        "hold_gap": pressure,
        "quant": quant, "problems": problems,
    }


def main(path):
    tempo, offset, charts = parse(path)
    print(f"\n=== {path}")
    print(f"    {tempo.header()} BPM, #OFFSET:{offset}")
    print(f"    {'chart':<10} {'mtr':>3} {'notes':>6} {'jump':>5} {'hold':>5} "
          f"{'nps':>5} {'peak':>5} {'jack%':>6} {'dbl%':>6} {'fast':>5} "
          f"{'cross%':>7} {'tight':>6} {'run@8th':>8} {'hold-gap':>9} "
          f"{'bal':>5} {'idiom':>6}")
    allprobs = []
    for diff, meter, measures in charts:
        a = audit(tempo, offset, diff, meter, measures)
        allprobs += a["problems"]
        if not a["notes"]:
            print(f"    {diff:<10} {meter:>3}  (empty)")
            continue
        pu = f"{a['tight_jumps']}/{a['njumps']}"
        runs = f"{a['offbeat_runs']}/{a['runs']}"
        hg = f"{1000*a['hold_gap']:6.0f}ms" if a["hold_gap"] else "       -"
        flag = "  <-- unbalanced" if a["balance"] < 0.45 else ""
        if a["tight_jumps"]:
            flag += f"  <-- {a['tight_jumps']} steps crowd a jump landing"
        if a["offbeat_runs"]:
            flag += f"  <-- {a['offbeat_runs']} runs start off-beat"
        if a["fast_dbl"]:
            flag += f"  <-- {a['fast_dbl']} leg switches at speed"
        idiom = f"{a['idiom']:6.3f}" if a["idiom"] is not None else "     -"
        print(f"    {diff:<10} {meter:>3} {a['notes']:>6} {a['jumps']:>5} "
              f"{a['holds']:>5} "
              f"{a['nps']:>5.2f} {a['peak_nps']:>5.2f} {a['jack_pct']:>5.1f}% "
              f"{a['dbl_pct']:>5.1f}% {a['fast_dbl']:>5} {a['cross_pct']:>6.1f}% "
              f"{pu:>6} {runs:>8} {hg:>9} "
              f"{a['balance']:>5.2f} {idiom}{flag}")
    if allprobs:
        print(f"\n    {len(allprobs)} structural problems:")
        for p in allprobs[:10]:
            print(f"      {p}")
    else:
        print("\n    structure OK")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
