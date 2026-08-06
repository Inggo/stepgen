#!/usr/bin/env python3
"""Get tempo and downbeat by tapping along, when analysis cannot settle it.

    python3 tap.py --title "Bubblin'" --pack "@Inggo's OGs"

Plays the song and records a tap on every press of Enter. Tap the beat you
would count -- the one you would clap to -- not the fastest thing you hear.
Ctrl-C when done.

Signal analysis fails on songs where several tempos fit equally well, which
is what a shuffle or a 3-against-2 groove looks like from the outside. The
listener resolves in seconds what the autocorrelation cannot resolve at all.
"""
import argparse, os, re, subprocess, sys, time
import numpy as np
import paths

SONGS_ROOT = paths.songs_root()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--songs-root", default=SONGS_ROOT)
    ap.add_argument("--start", type=float, default=0.0,
                    help="seconds into the song to start playing")
    ap.add_argument("--per-tap", type=float, default=1.0,
                    help="beats per tap; use 2 if the beat is too fast to "
                         "tap comfortably")
    a = ap.parse_args()

    outdir = os.path.join(a.songs_root, a.pack, a.title)
    music = os.path.join(outdir, "song.ogg")
    if not os.path.exists(music):
        raise SystemExit(f"no song.ogg in {outdir}")

    print(f"\n{a.title}")
    print("  Tap Enter on each beat. Ctrl-C when you have enough (20+ is plenty).")
    print("  Starting in 2 seconds...\n")
    time.sleep(2)

    # stdin=DEVNULL so ffplay cannot swallow the keystrokes meant for us.
    play = subprocess.Popen(
        [paths.tool("ffplay"), "-autoexit", "-nodisp", "-loglevel", "quiet",
         "-ss", str(a.start), music],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.monotonic()

    taps = []
    try:
        for line in sys.stdin:
            taps.append(time.monotonic() - t0)
            if len(taps) > 1:
                bpm = 60.0 * a.per_tap / np.median(np.diff(taps))
                print(f"  tap {len(taps):3d}   ~{bpm:7.2f} BPM", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        play.terminate()

    if len(taps) < 6:
        raise SystemExit("\nneed at least 6 taps")

    t = np.array(taps)
    # Least squares through the taps: slope is the beat period, and using
    # every tap averages out the jitter in any single one.
    k = np.arange(len(t))
    slope, intercept = np.polyfit(k, t, 1)
    bpm = 60.0 * a.per_tap / slope
    resid = t - (slope * k + intercept)

    print(f"\n  {len(taps)} taps over {t[-1]-t[0]:.1f}s")
    print(f"  tempo      {bpm:.2f} BPM   (tap jitter {resid.std()*1000:.0f} ms)")
    print(f"  first tap  {a.start + t[0]:.3f}s into the song")
    print(f"\n  rebuild with:\n")
    print(f"    --bpm-hint {bpm:.2f}\n")
    if resid.std() > 0.08:
        print("  Jitter is high -- the fit may be poor. Try again, or use "
              "--per-tap 2 if the beat is fast.\n")


if __name__ == "__main__":
    main()
