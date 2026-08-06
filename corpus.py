#!/usr/bin/env python3
"""Extract features and patterns from hand-made charts in the local library.

Two things come out of this, and both replace guesswork in the generator:

  * per-chart features paired with the human-assigned meter, so difficulty
    ratings can be regressed instead of invented
  * column n-grams, so placement can follow idiom real stepartists use
    instead of only minimising discomfort

Usage:
    python3 corpus.py scan [--root DIR] [--out corpus.npz]
    python3 corpus.py stats
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict
import numpy as np
import paths

SONGS = paths.songs_root()
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus.json")

# Only learn from official DDR packs.
#
# The community packs in this library are systematically denser than DDR at
# the same block rating -- their meter 5 sits at 2.34 nps where DDR's sits at
# 1.77, and the gap holds all the way up. Mixing them in taught the meter
# model that a given density is easier than DDR would call it, so generated
# charts came out under-rated against the ratings the player actually knows.
# Their step vocabulary is also written for whatever input device the author
# used; DDR's is written for a pad.
#
# This also excludes the generator's own output, which would otherwise be
# read back in as if it were evidence.
PACKS = r"DDR"

# Mirror map: left/right swap. Doubles the data and, more importantly, makes
# a staircase the same object regardless of which side it starts on.
MIRROR = {0: 3, 1: 1, 2: 2, 3: 0}


def parse_bpms(raw):
    out = []
    for entry in raw.split(","):
        if "=" not in entry:
            continue
        b, v = entry.split("=")[:2]
        try:
            out.append((float(b), float(v)))
        except ValueError:
            pass
    return sorted(out) or None


def beat_to_time(bpms):
    """Piecewise map from beat to seconds. Stops are ignored -- they shift
    absolute times but barely affect the density statistics we want."""
    pts = [(bpms[0][0], 0.0, bpms[0][1])]
    for i in range(1, len(bpms)):
        pb, pt, pv = pts[-1]
        b = bpms[i][0]
        pts.append((b, pt + (b - pb) * 60.0 / pv, bpms[i][1]))

    def f(beat):
        lo = 0
        for i, (b, _, _) in enumerate(pts):
            if b <= beat:
                lo = i
            else:
                break
        b0, t0, v0 = pts[lo]
        return t0 + (beat - b0) * 60.0 / v0
    return f


def split_charts(txt, path):
    """Yield (stepstype, difficulty, meter, notedata) for .sm and .ssc alike."""
    if "#NOTEDATA:" in txt:
        for block in txt.split("#NOTEDATA:")[1:]:
            st = re.search(r"#STEPSTYPE:([^;]*);", block)
            df = re.search(r"#DIFFICULTY:([^;]*);", block)
            mt = re.search(r"#METER:([^;]*);", block)
            if not (st and df and mt and "#NOTES:" in block):
                continue
            body = block.split("#NOTES:", 1)[1].split(";", 1)[0]
            try:
                meter = int(float(mt.group(1).strip()))
            except ValueError:
                continue
            yield st.group(1).strip(), df.group(1).strip(), meter, body
    else:
        for block in re.findall(r"#NOTES:(.*?);", txt, re.S):
            parts = block.split(":")
            if len(parts) < 6:
                continue
            try:
                meter = int(float(parts[3].strip()))
            except ValueError:
                continue
            yield parts[0].strip(), parts[2].strip(), meter, parts[5]


def chart_events(body, t_of_beat):
    """[(time, [columns], [chars])] for every row that has something on it."""
    events = []
    for mi, measure in enumerate(body.strip().split(",")):
        lines = [l.strip() for l in measure.strip().split("\n") if l.strip()]
        lines = [l for l in lines if not l.startswith("//")]
        n = len(lines)
        if not n:
            continue
        for li, line in enumerate(lines):
            if len(line) < 4:
                continue
            cols = [c for c in range(4) if line[c] in "12"]
            if cols:
                events.append((t_of_beat(mi * 4 + 4 * li / n), cols,
                               [line[c] for c in cols], n))
    return events


def features(events, meter):
    if len(events) < 40:
        return None
    times = np.array([e[0] for e in events])
    counts = np.array([len(e[1]) for e in events])
    span = times[-1] - times[0]
    if span < 30:
        return None

    # Peak sustained density: the 95th percentile of a 4-second sliding sum
    # is far more stable than the single busiest window.
    win = []
    for t in times:
        win.append(counts[(times >= t) & (times < t + 4.0)].sum() / 4.0)
    win = np.array(win)

    holds = sum(1 for e in events for ch in e[2] if ch == "2")
    quant = Counter(e[3] for e in events)
    fine = sum(v for k, v in quant.items() if k >= 16) / max(1, len(events))

    gaps = np.diff(times)
    gaps = gaps[gaps > 0.02]
    return {
        "meter": meter,
        "notes": int(counts.sum()),
        "span": float(span),
        "nps": float(counts.sum() / span),
        "peak_nps": float(np.percentile(win, 95)),
        "max_nps": float(win.max()),
        "jump_rate": float((counts > 1).mean()),
        "hold_rate": float(holds / max(1, len(events))),
        "fine_quant": float(fine),
        # Fastest sustained burst: 5th percentile of inter-note gaps.
        "burst_nps": float(1.0 / np.percentile(gaps, 5)) if len(gaps) > 20 else 0.0,
    }


def ngrams(events, order=3):
    """Mirror-augmented column transitions from single-note rows."""
    seq = [e[1][0] for e in events if len(e[1]) == 1]
    out = Counter()
    for cols in (seq, [MIRROR[c] for c in seq]):
        for i in range(order, len(cols)):
            out[(tuple(cols[i - order:i]), cols[i])] += 1
    return out


def scan(root, out_path, packs=PACKS):
    rows, grams = [], Counter()
    keep = re.compile(packs) if packs else None
    files, excluded = [], set()
    for dirpath, _, names in os.walk(root):
        for nm in names:
            if not nm.lower().endswith((".sm", ".ssc")):
                continue
            path = os.path.join(dirpath, nm)
            pack = os.path.relpath(path, root).split(os.sep)[0]
            if keep and not keep.search(pack):
                excluded.add(pack)
                continue
            files.append(path)
    print(f"{len(files)} stepfiles under {root}")
    if excluded:
        print(f"  excluded packs: {', '.join(sorted(excluded))}")

    seen = set()
    skipped = 0
    for i, path in enumerate(files):
        if i % 500 == 0:
            print(f"  {i}/{len(files)}  charts={len(rows)}")
        try:
            txt = open(path, encoding="utf-8", errors="replace").read().replace("\r", "")
        except OSError:
            continue
        m = re.search(r"#BPMS:([^;]*);", txt)
        if not m:
            continue
        bpms = parse_bpms(m.group(1))
        if not bpms or any(v <= 0 or v > 900 for _, v in bpms):
            continue
        t_of_beat = beat_to_time(bpms)
        pack = os.path.relpath(path, root).split(os.sep)[0]

        for stepstype, diff, meter, body in split_charts(txt, path):
            if stepstype != "dance-single" or not (1 <= meter <= 20):
                continue
            # .ssc files sit beside their .sm twin; do not count both.
            key = (path.rsplit(".", 1)[0], diff, meter)
            if key in seen:
                continue
            seen.add(key)
            try:
                events = chart_events(body, t_of_beat)
            except Exception:
                skipped += 1
                continue
            f = features(events, meter)
            if f is None:
                skipped += 1
                continue
            f["pack"] = pack
            f["difficulty"] = diff
            rows.append(f)
            grams.update(ngrams(events))

    print(f"{len(rows)} usable dance-single charts ({skipped} skipped)")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"charts": rows,
                   "ngrams": [[list(k[0]), k[1], v] for k, v in grams.items()]},
                  fh)
    print(f"wrote {out_path}")


# Adding jump rate, hold rate or quantisation mix on top of these moves MAE by
# less than 0.01, so they are left out. The sqrt(nps) term is not decoration:
# a purely linear fit over-rates the bottom of the scale by nearly two points
# (a real meter-1 chart predicts as a 3) because difficulty grows faster than
# density does down there.
METER_FEATURES = ["nps", "peak_nps", "burst_nps"]


def meter_vector(f):
    return [1.0, f["nps"], f["peak_nps"], f["burst_nps"], f["nps"] ** 0.5]
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "meter_model.json")


def fit_meter(charts=None):
    charts = charts if charts is not None else load()[0]
    y = np.array([c["meter"] for c in charts], float)
    X = np.array([meter_vector(c) for c in charts])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    err = np.abs(np.round(X @ w) - y)
    return w, {"n": len(charts), "mae": float(err.mean()),
               "within1": float((err <= 1).mean()),
               "within2": float((err <= 2).mean())}


def save_meter_model(path=MODEL):
    w, q = fit_meter()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"features": METER_FEATURES, "coef": list(w),
                   "quality": q}, fh, indent=2)
    print(f"wrote {path}")
    print(f"  n={q['n']}  MAE={q['mae']:.2f}  "
          f"within1={100*q['within1']:.1f}%  within2={100*q['within2']:.1f}%")
    for name, c in zip(["intercept"] + METER_FEATURES + ["sqrt(nps)"], w):
        print(f"  {name:<12} {c:+.4f}")
    return w, q


NGRAM_ORDER = 3
NGRAM_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "ngram_model.json")
_ngram = None


def save_ngram_model(path=NGRAM_MODEL):
    """Export just the transition counts.

    corpus.json is a couple of megabytes, nearly all of it the per-chart
    feature dump. The counts the generator actually needs at runtime are a
    few hundred numbers, so they ship separately and corpus.json stays out
    of the repository.
    """
    grams = load()[1]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([[list(k[0]), k[1], v] for k, v in sorted(grams.items())], fh)
    print(f"wrote {path} ({os.path.getsize(path)} bytes, {len(grams)} entries)")


def ngram_model(grams=None, min_count=40):
    """Backoff P(next column | previous columns), as log probabilities.

    Backs off to shorter context when a trigram is too rare to trust, and
    ends at the unigram, so every context returns something usable.
    """
    if grams is None:
        grams = load()[1]
    tables = {k: defaultdict(lambda: np.zeros(4))
              for k in range(NGRAM_ORDER + 1)}
    for (ctx, nxt), v in grams.items():
        for k in range(NGRAM_ORDER + 1):
            tables[k][tuple(ctx[len(ctx) - k:]) if k else ()][nxt] += v

    logp = {}
    for k, table in tables.items():
        for ctx, arr in table.items():
            total = arr.sum()
            if total >= min_count:
                logp[(k, ctx)] = np.log((arr + 0.5) / (total + 2.0))

    uniform = np.log(np.full(4, 0.25))

    def score(ctx):
        ctx = tuple(ctx)
        for k in range(min(NGRAM_ORDER, len(ctx)), -1, -1):
            hit = logp.get((k, ctx[len(ctx) - k:] if k else ()))
            if hit is not None:
                return hit
        return uniform
    return score


def get_ngram_model(path=NGRAM_MODEL):
    global _ngram
    if _ngram is None:
        with open(path, encoding="utf-8") as fh:
            grams = Counter({(tuple(a), b): v for a, b, v in json.load(fh)})
        _ngram = ngram_model(grams)
    return _ngram


_model = None


def predict_meter(feats, path=MODEL):
    """Meter from measured density, fitted against hand-rated charts."""
    global _model
    if _model is None:
        with open(path, encoding="utf-8") as fh:
            _model = json.load(fh)
    v = sum(a * b for a, b in zip(_model["coef"], meter_vector(feats)))
    return int(np.clip(round(v), 1, 20))


def load(path=CACHE):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    grams = Counter({(tuple(a), b): v for a, b, v in d["ngrams"]})
    return d["charts"], grams


def stats():
    charts, grams = load()
    meters = np.array([c["meter"] for c in charts])
    print(f"{len(charts)} charts, {len(set(c['pack'] for c in charts))} packs")
    print(f"meter range {meters.min()}-{meters.max()}, median {np.median(meters):.0f}")
    print("\nmeter  n     nps    peak   burst  jump%  hold%")
    for m in range(1, 21):
        sel = [c for c in charts if c["meter"] == m]
        if len(sel) < 5:
            continue
        f = lambda k: np.median([c[k] for c in sel])
        print(f"{m:5d} {len(sel):5d} {f('nps'):6.2f} {f('peak_nps'):6.2f} "
              f"{f('burst_nps'):6.2f} {100*f('jump_rate'):5.1f} "
              f"{100*f('hold_rate'):5.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "stats", "fit"])
    ap.add_argument("--root", default=SONGS)
    ap.add_argument("--out", default=CACHE)
    ap.add_argument("--packs", default=PACKS,
                    help="regex a pack name must match to be learned from; "
                         "empty string scans everything")
    a = ap.parse_args()
    if a.cmd == "scan":
        scan(a.root, a.out, a.packs)
    elif a.cmd == "fit":
        save_meter_model()
        save_ngram_model()
    else:
        stats()
