#!/usr/bin/env python3
"""Detect sustained notes worth charting as holds.

A hold tracks a *held musical note* -- a vocal line, a synth pad, a guitar
sustain. The obvious test, "no onsets during the span", does not work: the
drums keep playing underneath and break every candidate. So separate the
harmonic content from the percussive first (median-filter HPSS) and look for
sustain only in the harmonic part, where the drums are no longer in the way.
"""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from analyze import SR

NFFT = 2048
HOP = 512
FPS = SR / HOP
TOP_HZ = 5000.0

# Musical lengths a hold may take, in beats. Under two beats it reads as a
# step with a tail rather than a hold worth pinning a foot for.
# Candidate hold lengths, in beats. Two beats was too strict to be useful:
# a singer holding a note across a chord change trips the harmonic-attack test
# immediately, so whole songs yielded five or six sustains against a budget of
# fourteen and the charts came out with four holds. A beat is still a hold.
LENGTHS = (1.0, 1.5, 2.0, 3.0, 4.0)


def _spectrogram(y):
    win = np.hanning(NFFT)
    nframes = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nframes)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * win, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
    keep = freqs <= TOP_HZ
    return S[:, keep], freqs[keep]


def harmonic(S, span=17):
    """Median-filter HPSS. Smoothing across time keeps steady tones and
    removes transients; smoothing across frequency does the opposite."""
    H = median_filter(S, size=(span, 1))
    P = median_filter(S, size=(1, span))
    mask = H ** 2 / (H ** 2 + P ** 2 + 1e-12)
    return S * mask


def analyse(y):
    """Harmonic energy envelope and harmonic-only onset strength."""
    S, freqs = _spectrogram(y)
    Hs = harmonic(S)

    energy = np.sqrt((Hs[:, freqs >= 200.0] ** 2).mean(axis=1))
    energy /= energy.max() + 1e-12

    logH = np.log1p(1000.0 * Hs)
    flux = np.maximum(np.diff(logH, axis=0), 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    flux -= uniform_filter1d(flux, size=int(FPS * 1.5))
    flux = np.maximum(flux, 0.0)
    flux /= flux.max() + 1e-12
    return energy, flux


def _at(env, t):
    f = np.clip(t * FPS - NFFT / (2.0 * HOP), 0, len(env) - 2)
    i0 = int(np.floor(f))
    frac = f - i0
    return env[i0] * (1 - frac) + env[i0 + 1] * frac


def find(y, onset_times, onset_env, tempo, min_gap_beats=1.0):
    """Return [(start_time, length_beats, strength)] for onsets that sustain."""
    energy, hflux = analyse(y)
    # Local period: under a tempo map a sustain's length in beats depends on
    # where in the song it falls, not on one number for the whole file.
    period_at = lambda t: tempo.period_at_beat(tempo.beat_of_t(t))
    floor = float(np.percentile(energy, 55))
    # A new harmonic attack ends the current note; drums no longer count.
    attack = float(np.percentile(hflux[hflux > 0], 80)) if (hflux > 0).any() else 1.0

    out = []
    for t0 in np.asarray(onset_times):
        base = _at(energy, t0)
        if base < floor:
            continue
        best = None
        for L in LENGTHS:
            span = L * period_at(t0)
            probe = np.linspace(t0 + 0.06, t0 + span - 0.05,
                                max(8, int(span * 30)))
            level = np.array([_at(energy, t) for t in probe])
            if level.min() < 0.55 * base:
                break
            if max(_at(hflux, t) for t in probe) > attack:
                break
            best = L
        if best is not None and best >= min_gap_beats:
            out.append((float(t0), float(best), float(base)))

    out.sort()
    kept = []
    for t, L, s in out:
        if kept and t < kept[-1][0] + kept[-1][1] * period_at(kept[-1][0]):
            continue
        kept.append((t, L, s))
    return kept
