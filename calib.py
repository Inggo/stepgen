#!/usr/bin/env python3
"""Measure the onset detector's timing bias against a known ground truth.

Synthesise percussive hits at exact times, run them through the real
pipeline, and see how far off the reported onsets are. No confounds from
codecs, human sync convention, or musical ambiguity.
"""
import numpy as np
from analyze import onset_envelope, SR, NFFT, FRAME_OFFSET
from drift import pick_onsets


def make_hit(kind, dur=0.30):
    t = np.arange(int(SR * dur)) / SR
    if kind == "kick":
        f = 120 * np.exp(-t * 30) + 45
        return np.sin(2 * np.pi * f * t) * np.exp(-t * 18)
    if kind == "snare":
        rng = np.random.default_rng(0)
        return (rng.standard_normal(len(t)) * 0.7 + np.sin(2 * np.pi * 190 * t)) \
            * np.exp(-t * 26)
    # hat
    rng = np.random.default_rng(1)
    x = rng.standard_normal(len(t))
    x -= np.convolve(x, np.ones(9) / 9, mode="same")   # crude high-pass
    return x * np.exp(-t * 90)


def run(kind, bpm=90.0, nbeats=180, true_beat0=0.4137):
    y = np.zeros(int(SR * (true_beat0 + nbeats * 60.0 / bpm + 1.0)))
    hit = make_hit(kind)
    truth = []
    for k in range(nbeats):
        t = true_beat0 + k * 60.0 / bpm
        i = int(round(t * SR))
        y[i:i + len(hit)] += hit
        truth.append(t)
    y *= 0.8 / np.abs(y).max()

    env = onset_envelope(y)
    times, _ = pick_onsets(env)
    truth = np.array(truth)

    errs = []
    for t in times:
        j = np.argmin(np.abs(truth - t))
        d = t - truth[j]
        if abs(d) < 0.15:
            errs.append(d)
    errs = np.array(errs) * 1000
    return len(errs), len(truth), errs.mean(), errs.std()


if __name__ == "__main__":
    print(f"current FRAME_OFFSET = {FRAME_OFFSET*1000:.1f} ms "
          f"(window {NFFT/SR*1000:.1f} ms)\n")
    print(f"{'sound':>7} {'found':>12} {'bias (ms)':>11} {'sd (ms)':>9}")
    print("-" * 42)
    biases = []
    for kind in ("kick", "snare", "hat"):
        n, tot, mean, sd = run(kind)
        biases.append(mean)
        print(f"{kind:>7} {n:>5}/{tot:<6} {mean:>11.1f} {sd:>9.1f}")
    print("-" * 42)
    extra = -np.mean(biases)
    print(f"\nmean residual bias: {np.mean(biases):+.1f} ms")
    print(f"FRAME_OFFSET should be {FRAME_OFFSET*1000:.1f} + {extra:.1f} "
          f"= {FRAME_OFFSET*1000 + extra:.1f} ms "
          f"({(FRAME_OFFSET*1000+extra)/(NFFT/SR*1000):.2f} x window)")
