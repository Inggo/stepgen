#!/usr/bin/env python3
"""Find repeated sections so repeated music gets repeated steps.

A chorus that plays three times should be charted the same way all three
times -- that repetition is most of what makes a chart feel authored rather
than generated. Nothing else in the pipeline can see this: the n-gram prior
looks three arrows back, and note selection works measure by measure.

Phrases are compared on chroma (pitch-class energy), which tracks the
harmony and melody while ignoring timbre and mix changes.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from analyze import decode, SR

NFFT = 4096
HOP = 1024
FPS = SR / HOP


def chroma(y):
    """Pitch-class energy per frame, normalised."""
    win = np.hanning(NFFT)
    nframes = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nframes)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * win, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)

    keep = (freqs > 55.0) & (freqs < 2000.0)
    pcs = np.round(12 * np.log2(freqs[keep] / 440.0)).astype(int) % 12
    S = S[:, keep]

    out = np.zeros((len(S), 12))
    for pc in range(12):
        out[:, pc] = S[:, pcs == pc].sum(axis=1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def bands(y, nbands=8):
    """Coarse log-frequency energy per frame -- a cheap timbre descriptor.

    Chroma alone cannot tell a verse from a chorus in a song that stays in
    one key; how the energy is spread across the spectrum can.
    """
    win = np.hanning(NFFT)
    nframes = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nframes)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * win, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
    edges = np.logspace(np.log10(40), np.log10(SR / 2), nbands + 1)
    out = np.zeros((len(S), nbands))
    for i in range(nbands):
        sel = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if sel.any():
            out[:, i] = np.log1p(S[:, sel].mean(axis=1))
    return out


def measure_features(y, bpm, beat0, measures):
    """One feature vector per phrase: chroma plus timbre, z-scored.

    Z-scoring each dimension across the song is what makes this usable.
    Raw cosine similarity between chroma vectors sits around 0.95 for every
    pair in a single-key song, leaving no room to separate a real repeat
    from an unrelated bar. Standardising first turns the comparison into a
    correlation against this song's own variation.
    """
    C = chroma(y)
    B = bands(y)
    F = np.hstack([C, B])
    period = 60.0 / bpm

    per_measure = []
    for m in range(measures):
        t0 = beat0 + m * 4 * period
        a = int(np.clip(t0 * FPS, 0, len(F) - 1))
        b = int(np.clip((t0 + 4 * period) * FPS, a + 1, len(F)))
        per_measure.append(F[a:b].mean(axis=0))
    per_measure = np.array(per_measure)
    per_measure -= per_measure.mean(axis=0)
    per_measure /= per_measure.std(axis=0) + 1e-9
    per_measure /= np.linalg.norm(per_measure, axis=1, keepdims=True) + 1e-9
    return per_measure


def repeats(feats, window=4, z=2.0, min_gap=4, floor=0.40):
    """Map each measure to the earlier measure it repeats, or itself.

    Windows slide measure by measure rather than sitting on a fixed grid: a
    chorus starting at measure 6 lines up with nothing if phrases are only
    compared at multiples of four, which is why a fixed grid finds almost
    no repeats in songs that obviously have them.

    The threshold is adaptive. A fixed cutoff cannot work across songs --
    a dense single-key track and a sparse modulating one have completely
    different baseline similarity.
    """
    n = len(feats)
    if n < window * 2 + min_gap:
        return list(range(n))

    S = feats @ feats.T
    m = n - window + 1
    sw = np.zeros((m, m))
    for k in range(window):
        sw += S[k:k + m, k:k + m]
    sw /= window

    off = sw[np.triu_indices(m, min_gap)]
    if len(off) < 4:
        return list(range(n))
    cut = max(floor, off.mean() + z * off.std())

    src = list(range(n))
    i = 0
    while i + window <= n:
        best, best_s = None, cut
        for j in range(0, i - min_gap + 1):
            # Only ever point at an original, never at another copy.
            if any(src[j + k] != j + k for k in range(window)):
                continue
            if sw[i, j] > best_s:
                best, best_s = j, sw[i, j]
        if best is not None:
            for k in range(window):
                src[i + k] = best + k
            i += window
        else:
            i += 1
    return src


# Density multiplier per named section role. A pre-chorus deliberately sits
# under the chorus: acoustically it is often just as loud and busy, and no
# amount of signal analysis recovers the fact that its job is to build
# tension rather than release it.
ROLE_DENSITY = {
    "intro": 0.70,
    "verse": 0.90,
    "prechorus": 1.00, "pre": 1.00,
    "build": 1.05,
    "chorus": 1.30, "hook": 1.30, "drop": 1.30,
    "bridge": 0.95,
    "solo": 1.15, "instrumental": 1.10,
    "break": 0.65, "breakdown": 0.65, "quiet": 0.65,
    "outro": 0.70,
    # No steps at all. For a passage the chart should sit out entirely -- a
    # spoken intro, a rubato bridge, a false ending -- where even the sparse
    # pulse a "break" keeps is wrong. Note this silences the section for
    # *every* difficulty; there is no way to sit out on Beginner alone.
    "silent": 0.0, "silence": 0.0, "none": 0.0, "skip": 0.0,
}


def parse_time(s):
    """'1:23' -> 83.0, '83' -> 83.0"""
    parts = str(s).strip().split(":")
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))


def parse_sections(spec):
    """'0:00=intro,0:14=chorus' -> [(seconds, role), ...]"""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"section {item!r} needs a role, e.g. 1:23=chorus")
        t, role = item.split("=", 1)
        role = role.strip().lower().replace("-", "").replace(" ", "")
        if role not in ROLE_DENSITY:
            raise SystemExit(f"unknown role {role!r}; known: "
                             + ", ".join(sorted(set(ROLE_DENSITY))))
        out.append((parse_time(t), role))
    return sorted(out)


def _role(s):
    r = s.strip().lower().replace("-", "").replace(" ", "")
    if r not in ROLE_DENSITY:
        raise SystemExit(f"unknown role {r!r}; known: "
                         + ", ".join(sorted(set(ROLE_DENSITY))))
    return r


def resolve(spec, y, bpm, beat0, measures, head=0.0):
    """Expand a bare role list into an explicit timed spec.

    'chorus, verse, verse' matches roles positionally against the detected
    boundaries, which is far less to type. It is resolved to times straight
    away and stored in that form: a positional list silently means something
    different if boundary detection ever changes, and a chart that quietly
    remaps its own sections is worse than one that never had labels.
    """
    if "=" in spec:
        return spec
    roles = [_role(r) for r in spec.split(",") if r.strip()]
    feats = measure_features(y, bpm, beat0, measures)
    spans_ = list(zip(boundaries(feats)[:-1], boundaries(feats)[1:]))
    period = 60.0 / bpm
    starts = [beat0 + a * 4 * period + head for a, _ in spans_]

    if len(roles) != len(spans_):
        listing = "  ".join(f"{i}:{int(t)//60}:{int(t)%60:02d}"
                            for i, t in enumerate(starts))
        raise SystemExit(
            f"got {len(roles)} roles but {len(spans_)} sections were "
            f"detected.\n  sections start at: {listing}\n"
            f"  run sections.py to see them, or give explicit times "
            f"(1:23=chorus)")

    return ", ".join(f"{int(t)//60}:{int(t)%60:02d}={r}"
                     for t, r in zip(starts, roles))


def explicit(spec, bpm, beat0, measures, head=0.0):
    """Density multipliers from user-supplied section starts.

    Times are on the *source* timeline -- what the user reads off YouTube --
    so `head`, the silence trimmed from the front, is subtracted here. Times
    then snap to the nearest measure, which is why seconds are precise
    enough: a measure runs well over a second.
    """
    marks = parse_sections(spec) if isinstance(spec, str) else sorted(spec)
    period = 60.0 / bpm
    starts = [max(0, min(measures - 1,
                         int(round((t - head - beat0) / (4 * period)))))
              for t, _ in marks]

    mult = np.ones(measures)
    out = []
    for i, (start, (t, role)) in enumerate(zip(starts, marks)):
        end = starts[i + 1] if i + 1 < len(starts) else measures
        if end <= start:
            continue
        m = ROLE_DENSITY[role]
        mult[start:end] = m
        out.append({"start": start, "end": end, "score": m, "mult": m,
                    "repeat": 0.0, "role": role})
    return mult, out


def _checkerboard(k):
    """Gaussian-tapered checkerboard kernel for novelty detection."""
    g = np.exp(-0.5 * (np.arange(-k, k) / (k / 2.0)) ** 2)
    K = np.outer(g, g)
    sign = np.ones((2 * k, 2 * k))
    sign[:k, k:] = sign[k:, :k] = -1.0
    return K * sign


def boundaries(feats, kernel=8, snap=4, min_len=8):
    """Section boundaries, as measure indices.

    Novelty peaks where the music before a point stops resembling the music
    after it. Boundaries are snapped to a multiple of `snap` measures because
    sections in this kind of music start on phrase boundaries, and an
    off-by-one-bar section start makes the density change land in the wrong
    place audibly.
    """
    n = len(feats)
    if n < kernel * 2 + 2:
        return [0, n]
    S = feats @ feats.T
    K = _checkerboard(kernel)
    nov = np.zeros(n)
    for i in range(kernel, n - kernel):
        nov[i] = (S[i - kernel:i + kernel, i - kernel:i + kernel] * K).sum()
    nov = np.maximum(nov - uniform_filter1d(nov, size=4 * kernel), 0)

    order = np.argsort(nov)[::-1]
    picked = [0, n]
    for i in order:
        if nov[i] <= 0:
            break
        b = int(round(i / snap) * snap)
        if b <= 0 or b >= n:
            continue
        if all(abs(b - p) >= min_len for p in picked):
            picked.append(b)
    return sorted(picked)


def sections(y, bpm, beat0, measures, loudness, activity,
             low=0.72, high=1.30):
    """Split the song into sections and score each one's intensity.

    Returns (per-measure density multiplier, list of sections).

    Note density should follow how intense a section *feels*, which is not
    the same as how many attacks it contains -- a chorus is often a wall of
    sustained sound with fewer onsets than the verse that precedes it.
    Ranking whole sections, rather than reacting measure to measure, is also
    what gives a chart contour instead of a jittery density curve.

    Known limitation: this ranks intensity, not chorus-ness, and the loudest
    section is not always the chorus. It will misread a ballad whose chorus
    strips back, a song with a loud bridge, or a heavily compressed master
    where every section sits within a decibel of the rest. The stronger
    chorus signal is structural and barely used here -- how many times a
    section's material *recurs* (a chorus returns three or more times, a
    bridge once). Raising `repeat`'s weight, and measuring it as a recurrence
    count rather than a fraction of bars, is the first thing to try if a song
    comes out ranked wrongly.
    """
    feats = measure_features(y, bpm, beat0, measures)
    bnds = boundaries(feats)

    def norm(v):
        lo, hi = np.percentile(v, 10), np.percentile(v, 90)
        return np.clip((v - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    nl, na = norm(np.asarray(loudness)), norm(np.asarray(activity))

    # Recurrence, counted symmetrically: how many sections share this one's
    # material, itself included. Counting "what fraction of my bars are
    # copies of something earlier" instead gives the *first* occurrence of a
    # chorus a score of zero, so a song that opens with its chorus penalises
    # exactly the section it should rank highest.
    spans_ = [(a, b) for a, b in zip(bnds[:-1], bnds[1:])]
    means = np.array([feats[a:b].mean(axis=0) for a, b in spans_])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-9
    ssim = means @ means.T
    off = ssim[np.triu_indices(len(ssim), 1)] if len(ssim) > 1 else np.zeros(1)
    same = max(0.45, off.mean() + 1.0 * off.std())
    recur = (ssim > same).sum(axis=1).astype(float)
    nr = norm(recur) if recur.max() > recur.min() else np.full(len(recur), 0.5)

    out = []
    for i, (a, b) in enumerate(spans_):
        # Recurrence now carries as much weight as loudness. Loudness alone
        # ranks a stripped-back chorus below the verse that precedes it;
        # how often a section comes back does not care how loud it is.
        score = (0.40 * nl[a:b].mean() + 0.20 * na[a:b].mean()
                 + 0.40 * nr[i])
        out.append({"start": a, "end": b, "score": float(score),
                    "repeat": float(recur[i])})

    scores = np.array([s["score"] for s in out])
    rank = norm(scores) if len(scores) > 2 else np.full(len(scores), 0.5)
    mult = np.ones(measures)
    for s, r in zip(out, rank):
        s["mult"] = float(low + (high - low) * r)
        mult[s["start"]:s["end"]] = s["mult"]
    return mult, out


def analyse(y, bpm, beat0, measures, window=4):
    """Returns a per-measure map: measure -> measure it should copy."""
    feats = measure_features(y, bpm, beat0, measures)
    return repeats(feats, window=window), feats


def spans(src):
    """Collapse a per-measure map into (start, source, length) runs."""
    out, i = [], 0
    while i < len(src):
        if src[i] == i:
            i += 1
            continue
        j = i
        while j + 1 < len(src) and src[j + 1] == src[j] + 1 and src[j + 1] != j + 1:
            j += 1
        out.append((i, src[i], j - i + 1))
        i = j + 1
    return out


if __name__ == "__main__":
    import sys
    y = decode(sys.argv[1])
    bpm, beat0 = float(sys.argv[2]), float(sys.argv[3])
    measures = int((len(y) / SR - beat0) / (60.0 / bpm) // 4)
    src, feats = analyse(y, bpm, beat0, measures)
    period = 60.0 / bpm
    print(f"{measures} measures")
    for start, source, length in spans(src):
        print(f"  measures {start:3d}-{start+length-1:<3d} "
              f"(t={beat0+start*4*period:6.1f}s) copy "
              f"{source:3d}-{source+length-1:<3d} "
              f"(t={beat0+source*4*period:6.1f}s)  [{length} bars]")
    n = sum(1 for i, s in enumerate(src) if s != i)
    print(f"\n{n}/{measures} measures are repeats ({100*n/max(1,measures):.0f}%)")
