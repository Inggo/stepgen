#!/usr/bin/env python3
"""Octave disambiguation: does the offbeat carry real onset energy?

If sampling halfway between beats finds nearly as much onset energy as the
beats themselves, the true tempo is the doubled one. Also reports subdivision
energy (4th/8th/12th/16th), which later drives note quantization.
"""
import sys
import numpy as np
from analyze import decode, onset_envelope, coarse_tempo, comb_score, refine, FPS


def sample_at(env, times_frames):
    t = np.clip(times_frames, 0, len(env) - 2)
    i0 = np.floor(t).astype(np.int64)
    frac = t - i0
    return env[i0] * (1 - frac) + env[i0 + 1] * frac


def grid_energy(env, bpm, beat0_frames, subdiv, which):
    """Mean energy at positions `which` (mod subdiv) of the subdivided grid."""
    period = 60.0 * FPS / bpm
    step = period / subdiv
    n = int((len(env) - 1 - beat0_frames) / step)
    k = np.arange(n)
    k = k[k % subdiv == which]
    if len(k) < 8:
        return 0.0
    return sample_at(env, beat0_frames + k * step).mean()


def resolve_octave(env, bpm, beat0_s, lo=95.0, hi=215.0):
    """Walk up octaves while the offbeat still carries real energy."""
    beat0 = beat0_s * FPS
    trail = []
    cur = bpm
    while True:
        on = grid_energy(env, cur, beat0, 2, 0)
        off = grid_energy(env, cur, beat0, 2, 1)
        ratio = off / on if on > 0 else 0.0
        trail.append((cur, on, off, ratio))
        # Offbeat nearly as strong as the onbeat => we are counting half-time.
        if ratio > 0.55 and cur * 2 <= hi * 1.35:
            cur *= 2
        else:
            break
    # Prefer a result inside the musically plausible band.
    best = cur
    while best < lo and best * 2 <= hi * 1.35:
        best *= 2
    while best > hi and best / 2 >= lo * 0.75:
        best /= 2
    return best, trail


def main(path):
    y = decode(path)
    env = onset_envelope(y)
    peaks = coarse_tempo(env)
    bpm0 = peaks[0][0]
    bpm, t0, _ = refine(env, bpm0)
    t0 %= 60.0 / bpm

    print(f"\n=== {path.split('/')[-1]}")
    print(f"raw best fit: {bpm:.3f} BPM, beat0={t0:.4f}s")

    final, trail = resolve_octave(env, bpm, t0)
    print("  octave ladder (offbeat/onbeat energy ratio):")
    for b, on, off, r in trail:
        verdict = "offbeat is real -> double it" if r > 0.55 else "offbeat is weak -> stop"
        print(f"    {b:8.3f} BPM  on={on:.4f} off={off:.4f} ratio={r:.3f}  {verdict}")

    # Re-fit precisely at the chosen octave.
    bpm, t0, _ = refine(env, final)
    t0 %= 60.0 / bpm
    print(f"  -> resolved: {bpm:.3f} BPM, beat0={t0:.4f}s, #OFFSET:{-t0:.4f}")

    beat0 = t0 * FPS
    print("  subdivision energy (share of on-beat energy):")
    base = grid_energy(env, bpm, beat0, 1, 0)
    for sub, label in ((2, "8ths "), (3, "12ths"), (4, "16ths")):
        offs = [grid_energy(env, bpm, beat0, sub, w) / base for w in range(1, sub)]
        print(f"    {label}: " + "  ".join(f"{v:.3f}" for v in offs))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
