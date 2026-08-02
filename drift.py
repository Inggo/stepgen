#!/usr/bin/env python3
"""Measure tempo drift by regressing onset timing error against time.

Assign each strong onset to its nearest 16th-note slot, then look at how the
residual evolves. A constant residual means the BPM is right; a linear trend
means it is wrong, and the slope tells us by how much.
"""
import sys
import numpy as np
from scipy.ndimage import maximum_filter1d
from analyze import decode, onset_envelope, FPS, FRAME_OFFSET


def pick_onsets(env, min_gap_s=0.06):
    """Local maxima above an adaptive threshold."""
    w = int(FPS * 0.5)
    thresh = maximum_filter1d(env, size=3) == env
    local_mean = np.convolve(env, np.ones(w) / w, mode="same")
    strong = env > (local_mean + 0.6 * env.std())
    idx = np.where(thresh & strong)[0]
    keep, last = [], -1e9
    for i in idx:
        if (i - last) / FPS >= min_gap_s:
            keep.append(i)
            last = i
    keep = np.array(keep)
    return keep / FPS + FRAME_OFFSET, env[keep]


def residuals(times, bpm, beat0, subdiv=4):
    """Signed distance from each onset to the nearest subdivision slot."""
    step = 60.0 / bpm / subdiv
    k = np.round((times - beat0) / step)
    return times - (beat0 + k * step)


def fit(times, weights, bpm0, beat0_0, subdiv=4, iters=6):
    bpm, beat0 = bpm0, beat0_0
    step = 60.0 / bpm / subdiv
    for _ in range(iters):
        r = residuals(times, bpm, beat0, subdiv)
        # Keep onsets that actually sit near the grid; drop off-grid noise.
        m = np.abs(r) < step * 0.25
        if m.sum() < 30:
            break
        t, rr, w = times[m], r[m], weights[m]
        # Weighted linear fit: residual = a + b*t
        A = np.vstack([np.ones_like(t), t]).T
        W = np.diag(w)
        coef = np.linalg.lstsq(A.T @ W @ A, A.T @ W @ rr, rcond=None)[0]
        a, b = coef
        beat0 = beat0 + a
        bpm = bpm / (1.0 + b)          # positive slope => grid is too slow
        step = 60.0 / bpm / subdiv
    r = residuals(times, bpm, beat0, subdiv)
    m = np.abs(r) < step * 0.25
    return bpm, beat0, r[m], m.sum(), len(times)


def main(path, bpm0, beat0_0):
    y = decode(path)
    env = onset_envelope(y)
    times, strengths = pick_onsets(env)
    dur = len(y) / 22050

    print(f"\n=== {path.split('/')[-1]}")
    print(f"{len(times)} onsets over {dur:.1f}s")

    bpm, beat0, res, used, total = fit(times, strengths, bpm0, beat0_0)
    print(f"  refined: {bpm:.4f} BPM, beat0={beat0 % (60.0/bpm):.4f}s")
    print(f"  {used}/{total} onsets on-grid, residual sd = {res.std()*1000:.1f} ms")

    # How much would each candidate drift by the end of the song?
    for cand in sorted({round(bpm, 3), round(bpm), round(bpm * 2) / 2}):
        step = 60.0 / cand / 4
        k = np.round((times - beat0) / step)
        r = times - (beat0 + k * step)
        m = np.abs(r) < step * 0.25
        if m.sum() < 30:
            continue
        A = np.vstack([np.ones(m.sum()), times[m]]).T
        slope = np.linalg.lstsq(A, r[m], rcond=None)[0][1]
        print(f"  at {cand:8.3f} BPM -> drift {slope*dur*1000:+7.1f} ms "
              f"across the song  ({m.sum()} onsets)")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
