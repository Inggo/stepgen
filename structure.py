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
