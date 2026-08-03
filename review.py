#!/usr/bin/env python3
"""Parse a generated .ssc back and audit it.

Deliberately independent of chart.py: it re-reads the file from disk and
re-derives footing from scratch, so a bug in the generator cannot hide here.
"""
import re, sys
import numpy as np

PANELS = {0: (0.0, 1.0), 1: (1.0, 0.0), 2: (1.0, 2.0), 3: (2.0, 1.0)}
NAMES = "LDUR"
VALID_ROWS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 192)


def foot_chart(singles, beam=32):
    """Best-effort footing for a fixed column sequence.

    Returns (double_steps, crossovers) for the cheapest assignment found,
    weighting double-steps above crossovers so the counts stay comparable
    to how the chart actually plays.
    """
    if not singles:
        return 0, 0
    # state: (lf, rf, last_foot) -> (cost, doubles, crossings)
    states = {(0, 3, None): (0.0, 0, 0)}
    prev_t = singles[0][0]

    for t, p in singles:
        gap = t - prev_t
        prev_t = t
        nxt = {}
        for (lf, rf, last), (cost, dbl, x) in states.items():
            for foot in (0, 1):
                nlf = p if foot == 0 else lf
                nrf = p if foot == 1 else rf
                d = dbl + (1 if last == foot else 0)
                cross = PANELS[nlf][0] > PANELS[nrf][0]
                xx = x + (1 if cross else 0)
                c = cost
                if last == foot:
                    c += 10.0 if gap < 0.5 else 3.0
                if cross:
                    c += 4.0
                key = (nlf, nrf, foot)
                if key not in nxt or c < nxt[key][0]:
                    nxt[key] = (c, d, xx)
        states = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:beam])

    _, d, x = min(states.values(), key=lambda v: v[0])
    return d, x


def parse(path):
    txt = open(path, encoding="utf-8").read().replace("\r", "")
    bpm = float(re.search(r"#BPMS:0\.000=([\d.]+);", txt).group(1))
    offset = float(re.search(r"#OFFSET:(-?[\d.]+);", txt).group(1))

    charts = []
    for block in txt.split("#NOTEDATA:;")[1:]:
        diff = re.search(r"#DIFFICULTY:(\w+);", block).group(1)
        meter = int(re.search(r"#METER:(\d+);", block).group(1))
        body = block.split("#NOTES:")[1].split(";")[0]
        measures = [[l.strip() for l in m.strip().split("\n") if l.strip()]
                    for m in body.split(",")]
        charts.append((diff, meter, measures))
    return bpm, offset, charts


def audit(bpm, offset, diff, meter, measures):
    period = 60.0 / bpm
    problems = []

    events = []   # (time, [panels])
    open_hold = {}          # column -> beat where its head sits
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
            for c, v in enumerate(line):
                if v == "2":
                    if c in open_hold:
                        problems.append(
                            f"beat {beat:.2f} col {NAMES[c]}: hold opened while "
                            f"one from beat {open_hold[c]:.2f} is still open")
                    open_hold[c] = beat
                    nholds += 1
                elif v == "3":
                    if c not in open_hold:
                        problems.append(
                            f"beat {beat:.2f} col {NAMES[c]}: hold end with no head")
                    else:
                        del open_hold[c]
                elif v == "1" and c in open_hold:
                    problems.append(
                        f"beat {beat:.2f} col {NAMES[c]}: step inside an open hold")
            panels = [c for c, v in enumerate(line) if v in "12"]
            if panels:
                events.append((-offset + beat * period, panels))
    for c, b in open_hold.items():
        problems.append(f"col {NAMES[c]}: hold from beat {b:.2f} never ends")

    if not events:
        return {"diff": diff, "meter": meter, "notes": 0, "problems": problems}

    times = np.array([t for t, _ in events])
    counts = np.array([len(p) for _, p in events])
    span = times[-1] - times[0]

    # Peak density over any 4-second window.
    peak = 0.0
    for t in times:
        peak = max(peak, counts[(times >= t) & (times < t + 4.0)].sum() / 4.0)

    # Jacks: consecutive single notes on the same panel. These force the same
    # foot twice, and are the signature failure of random column choice.
    singles = [(t, p[0]) for t, p in events if len(p) == 1]
    jacks = sum(1 for i in range(1, len(singles))
                if singles[i][1] == singles[i - 1][1]
                and singles[i][0] - singles[i - 1][0] < 0.5)

    # Foot the chart the way a player would: search for the assignment that
    # minimises double-steps first, crossovers second. Strict alternation
    # would overstate crossovers by refusing the double-steps a player
    # would actually take.
    best_d, best_x = foot_chart(singles)

    # Panel balance. A chart can be perfectly comfortable and still be junk if
    # it only ever uses two of the four arrows, so measure that directly.
    use = np.zeros(4)
    for _, p in events:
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
    njumps = sum(1 for _, p in events if len(p) > 1)

    idiom = None
    try:
        import corpus
        ng = corpus.get_ngram_model()
        seq = [p[0] for _, p in events if len(p) == 1]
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
        "cross_pct": 100.0 * best_x / max(1, len(singles)),
        "panels": panel_use, "balance": balance, "idiom": idiom,
        "tight_jumps": tight, "njumps": njumps,
        "quant": quant, "problems": problems,
    }


def main(path):
    bpm, offset, charts = parse(path)
    print(f"\n=== {path}")
    print(f"    {bpm} BPM, #OFFSET:{offset}")
    print(f"    {'chart':<10} {'mtr':>3} {'notes':>6} {'jump':>5} {'hold':>5} "
          f"{'nps':>5} {'peak':>5} {'jack%':>6} {'dbl%':>6} "
          f"{'cross%':>7} {'tight':>6} {'bal':>5} {'idiom':>6}")
    allprobs = []
    for diff, meter, measures in charts:
        a = audit(bpm, offset, diff, meter, measures)
        allprobs += a["problems"]
        if not a["notes"]:
            print(f"    {diff:<10} {meter:>3}  (empty)")
            continue
        pu = f"{a['tight_jumps']}/{a['njumps']}"
        flag = "  <-- unbalanced" if a["balance"] < 0.45 else ""
        if a["tight_jumps"]:
            flag += f"  <-- {a['tight_jumps']} steps crowd a jump landing"
        idiom = f"{a['idiom']:6.3f}" if a["idiom"] is not None else "     -"
        print(f"    {diff:<10} {meter:>3} {a['notes']:>6} {a['jumps']:>5} "
              f"{a['holds']:>5} "
              f"{a['nps']:>5.2f} {a['peak_nps']:>5.2f} {a['jack_pct']:>5.1f}% "
              f"{a['dbl_pct']:>5.1f}% {a['cross_pct']:>6.1f}% {pu:>22} "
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
