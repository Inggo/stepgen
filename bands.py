#!/usr/bin/env python3
"""Settle the tempo octave using the drum pattern.

In 4/4 pop/rock the kick sits on beat 1 (often 3) and the snare answers on
2 and 4. Profiling low/mid band energy across an 8-slot grid shows whether
the pattern repeats every 4 slots or every 8 -- which pins the real beat.
"""
import sys
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from analyze import decode, SR, NFFT, HOP, FPS

BANDS = {"low (kick)": (30, 150), "mid (snare)": (200, 1600), "high (hat)": (6000, 11000)}


def band_envelopes(y):
    win = np.hanning(NFFT)
    nframes = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nframes)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * win, axis=1))
    S = np.log1p(1000.0 * S)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)

    out = {}
    for name, (lo, hi) in BANDS.items():
        sel = (freqs >= lo) & (freqs < hi)
        band = S[:, sel]
        prev = maximum_filter1d(band[:-1], size=3, axis=1)
        flux = np.maximum(band[1:] - prev, 0.0).sum(axis=1)
        flux = np.concatenate([[0.0], flux])
        flux -= uniform_filter1d(flux, size=int(FPS * 1.5))
        flux = np.maximum(flux, 0.0)
        if flux.max() > 0:
            flux /= flux.max()
        out[name] = flux
    return out


def slot_profile(env, bpm, beat0_s, slots):
    """Mean energy in each slot of a `slots`-long grid of beats at `bpm`."""
    period = 60.0 * FPS / bpm
    beat0 = beat0_s * FPS
    n = int((len(env) - 1 - beat0) / period)
    prof = []
    for s in range(slots):
        k = np.arange(s, n, slots)
        t = np.clip(beat0 + k * period, 0, len(env) - 2)
        i0 = np.floor(t).astype(np.int64)
        frac = t - i0
        prof.append((env[i0] * (1 - frac) + env[i0 + 1] * frac).mean())
    return np.array(prof)


def bar(v, peak):
    return "#" * int(round(24 * v / peak)) if peak > 0 else ""


def main(path, bpm, beat0):
    y = decode(path)
    envs = band_envelopes(y)
    print(f"\n=== {path.split('/')[-1]}")
    print(f"grid: {bpm} BPM, beat0={beat0}s  (slot = one {bpm}-BPM beat)\n")

    for name, env in envs.items():
        prof = slot_profile(env, bpm, beat0, 8)
        peak = prof.max()
        print(f"  {name}")
        for i, v in enumerate(prof):
            print(f"    slot {i}: {v:.4f} {bar(v, peak)}")
        # Does the pattern repeat every 4 slots, or only every 8?
        a, b = prof[:4], prof[4:]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        sim = float(np.dot(a, b) / denom) if denom > 0 else 0.0
        print(f"    first-half vs second-half similarity: {sim:.3f}\n")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
