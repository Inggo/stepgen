#!/usr/bin/env python3
"""Mix an accented 4/4 metronome over a slice of the song.

Downbeat gets a high click, the other three beats a low one. Whichever
version puts the accent on the musical "one" is the correct tempo octave.
"""
import subprocess, sys
import numpy as np
import paths

SR = 44100


def click(freq, dur=0.045, amp=0.5):
    t = np.arange(int(SR * dur)) / SR
    env = np.exp(-t * 55.0)
    return amp * env * np.sin(2 * np.pi * freq * t)


def build(path, bpm, beat0, start, length, out, beats_per_bar=4):
    raw = subprocess.run(
        [paths.tool("ffmpeg"), "-nostdin", "-v", "error", "-ss", str(start),
         "-t", str(length), "-i", path,
         "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    y = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    y *= 0.7 / (np.abs(y).max() + 1e-9)

    hi, lo = click(1600, amp=0.55), click(800, amp=0.32)
    period = 60.0 / bpm

    # First beat index at or after `start`, and its position within the bar.
    k0 = int(np.ceil((start - beat0) / period))
    k = k0
    while True:
        t = beat0 + k * period - start
        i = int(round(t * SR))
        if i >= len(y):
            break
        c = hi if k % beats_per_bar == 0 else lo
        n = min(len(c), len(y) - i)
        if i >= 0:
            y[i:i + n] += c[:n]
        k += 1

    y = np.clip(y, -1.0, 1.0)
    subprocess.run(
        [paths.tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ac", "1",
         "-ar", str(SR), "-i", "-", out],
        input=y.astype(np.float32).tobytes(), check=True)
    print(f"  wrote {out}  ({bpm:.2f} BPM, {beats_per_bar} beats/bar, "
          f"downbeat every {beats_per_bar*period:.3f}s)")


if __name__ == "__main__":
    path, start, length = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    # Entries are (bpm, beat0, tag) or (bpm, beat0, tag, beats_per_bar).
    for entry in eval(sys.argv[4]):
        bpm, beat0, tag = entry[:3]
        bars = entry[3] if len(entry) > 3 else 4
        build(path, bpm, beat0, start, length,
              f"click_{tag}.wav", beats_per_bar=bars)
