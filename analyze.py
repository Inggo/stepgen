#!/usr/bin/env python3
"""BPM + offset detection for stepfile authoring.

Pipeline: ffmpeg decode -> log-spectral-flux onset envelope -> autocorrelation
for coarse tempo -> comb-filter fit over (bpm, phase) for precise tempo+offset.
"""
import subprocess, sys, json
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
import paths

SR = 22050
NFFT = 2048
HOP = 128
FPS = SR / HOP  # ~172 frames/sec

# Frames are indexed by their first sample, so reported onsets land early.
# The flux peaks once the attack has entered the window, near its trailing
# edge rather than its centre -- calib.py measures 0.93 x window against
# synthetic hits, consistent across kick/snare/hat to within 2ms. Re-run
# calib.py if NFFT, HOP or the flux definition change.
FRAME_OFFSET = 0.926 * NFFT / SR


def decode(path):
    # -nostdin and DEVNULL are both required, not belt-and-braces. ffmpeg
    # reads stdin for interactive keypresses; inheriting a live terminal lets
    # it consume input or take SIGTTIN and stop dead, which looks exactly
    # like a hang. It never reproduces under a harness that redirects stdin.
    cmd = [paths.tool("ffmpeg"), "-nostdin", "-v", "error", "-i", path,
           "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True,
                         stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def onset_envelope(y):
    """Log-compressed spectral flux with a mel-ish band weighting."""
    win = np.hanning(NFFT)
    nframes = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nframes)[:, None]
    frames = y[idx] * win
    S = np.abs(np.fft.rfft(frames, axis=1))
    S = np.log1p(1000.0 * S)

    # SuperFlux-style: compare against a max-filtered previous frame so that
    # vibrato/portamento doesn't register as an onset.
    prev = maximum_filter1d(S[:-1], size=3, axis=1)
    flux = np.maximum(S[1:] - prev, 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])

    # Remove slow drift, keep positive part.
    flux = flux - uniform_filter1d(flux, size=int(FPS * 1.5))
    flux = np.maximum(flux, 0.0)
    if flux.max() > 0:
        flux /= flux.max()
    return flux


def coarse_tempo(env, bpm_lo=55.0, bpm_hi=250.0):
    """Autocorrelation of the onset envelope, with a log-normal prior at 120."""
    e = env - env.mean()
    n = len(e)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, nfft)) ** 2)[:n]
    ac /= (ac[0] + 1e-12)

    lags = np.arange(1, n)
    bpms = 60.0 * FPS / lags
    keep = (bpms >= bpm_lo) & (bpms <= bpm_hi)
    lags, bpms = lags[keep], bpms[keep]
    strength = ac[lags]

    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 1.1) ** 2)
    scored = strength * prior

    # Top few well-separated peaks.
    order = np.argsort(scored)[::-1]
    peaks = []
    for i in order:
        if all(abs(np.log2(bpms[i] / b)) > 0.05 for b, _ in peaks):
            peaks.append((bpms[i], scored[i]))
        if len(peaks) >= 4:
            break
    return peaks


def comb_score(env, bpm, phases):
    """Sum of onset energy sampled at beat times, for each candidate phase."""
    period = 60.0 * FPS / bpm            # frames per beat
    nbeats = int((len(env) - 1 - phases.max()) / period)
    if nbeats < 8:
        return np.zeros_like(phases)
    k = np.arange(nbeats)
    t = phases[:, None] + k[None, :] * period   # (nphase, nbeats)
    i0 = np.floor(t).astype(np.int64)
    frac = t - i0
    i0 = np.clip(i0, 0, len(env) - 2)
    vals = env[i0] * (1 - frac) + env[i0 + 1] * frac
    return vals.mean(axis=1)


def refine(env, bpm0):
    """Two-stage joint fit of tempo and phase around a coarse estimate."""
    best = None
    for span, step, nphase in ((1.5, 0.02, 192), (0.03, 0.0005, 1024)):
        center = bpm0 if best is None else best[0]
        cand = np.arange(center - span, center + span + 1e-9, step)
        for bpm in cand:
            period = 60.0 * FPS / bpm
            phases = np.linspace(0, period, nphase, endpoint=False)
            sc = comb_score(env, bpm, phases)
            j = int(np.argmax(sc))
            if best is None or sc[j] > best[2]:
                best = (bpm, phases[j] / FPS + FRAME_OFFSET, sc[j])
    return best  # (bpm, beat0_seconds, score)


def analyze(path):
    y = decode(path)
    dur = len(y) / SR
    env = onset_envelope(y)

    peaks = coarse_tempo(env)
    results = []
    seen = []
    for bpm, _ in peaks:
        for mult in (0.5, 1.0, 2.0):
            b = bpm * mult
            if not (60.0 <= b <= 260.0):
                continue
            if any(abs(b - s) < 0.6 for s in seen):
                continue
            seen.append(b)
            results.append(refine(env, b))

    results.sort(key=lambda r: -r[2])
    return {"path": path, "duration": dur, "candidates": results[:6]}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = analyze(p)
        print(f"\n=== {p.split('/')[-1]}")
        print(f"duration: {r['duration']:.3f}s")
        top = r["candidates"][0][2]
        for bpm, t0, sc in r["candidates"]:
            # Wrap beat 0 back to the first beat inside the audio.
            period = 60.0 / bpm
            t0 = t0 % period
            print(f"  {bpm:8.3f} BPM   beat0={t0:7.4f}s   "
                  f"#OFFSET:{-t0:.4f}   score={sc/top:.3f}")
