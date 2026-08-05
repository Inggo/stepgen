#!/usr/bin/env python3
"""Look at a finished song and say what is probably wrong with it.

Everything here only ever *suggests*. The generator has no way to tell a
deliberate half-time reading from a wrong one, or a syncopated intro from a
misplaced barline, and every attempt to decide those automatically has ended
up moving songs that were already right. What it can do is notice the
symptoms and print the command that investigates each one.

    python3 diagnose.py --title "Song" --pack "My Pack"
"""
import argparse, os, re
import numpy as np

import timing
from tempo import Tempo
from analyze import decode, onset_envelope, SR
from drift import pick_onsets, fit

SONGS_ROOT = "/home/inggo/itgmania/Songs"

# Below this share of onsets landing on the grid, the tempo is suspect. Healthy
# songs in this library sit at 85-96%; the two that were genuinely in the wrong
# tempo octave measured 42% and 48%.
POOR_FIT = 0.70
# A relation has to beat the current tempo by this much before it is worth
# mentioning -- see timing.RELATIONS for why an octave is nearly a tie.
RELATION_MARGIN = 0.08
# Seconds of unused audio worth pointing out.
TAIL = 5.0


def bar_phase(txt):
    """Where the first note sits inside its bar, in beats.

    Beginner is the reference because it is quarter-notes only, so its first
    note is on a beat and the number comes out whole.
    """
    for want in ("Beginner", "Easy", "Medium"):
        for blk in txt.split("#NOTEDATA:;")[1:]:
            if f"#DIFFICULTY:{want};" not in blk:
                continue
            body = blk.split("#NOTES:")[1].split(";")[0]
            for mi, meas in enumerate(body.split(",")):
                lines = [l.strip() for l in meas.strip().split("\n") if l.strip()]
                for li, l in enumerate(lines):
                    if any(c in "12" for c in l):
                        return (mi * 4 + 4 * li / len(lines)) % 4
    return None


def grid_fit(y, tempo):
    """Fraction of onsets landing on a 16th, within a quarter of one.

    The tolerance has to scale with the grid or the number is not comparable
    across tempos, and comparing across tempos is the whole point. A fixed
    window in milliseconds looks fairer and is not: at 210 BPM a 16th is 71ms
    apart, so +-30ms covers most of the timeline and nearly every onset counts
    as on-grid. That bias had this file recommending 210 BPM for a song that
    plays correctly at 70.

    This is the same measure timing.fit uses, so a suggestion here cannot
    contradict what the resolver decided.
    """
    t, s = pick_onsets(onset_envelope(y))
    if not len(t):
        return 0.0
    _, _, _, used, total = fit(t, s, tempo.bpm, tempo.beat0)
    return float(used / total) if total else 0.0


def suggest(outdir, y=None, quiet=False):
    """Return a list of (headline, command) pairs. Empty means nothing found."""
    path = os.path.join(outdir, "song.ssc")
    txt = open(path, encoding="utf-8").read().replace("\r", "")
    title = re.search(r"#TITLE:([^;]*);", txt).group(1).strip()
    pack = os.path.basename(os.path.dirname(outdir))
    offset = float(re.search(r"#OFFSET:(-?[\d.]+);", txt).group(1))
    raw = re.search(r"#BPMS:([^;]*);", txt).group(1)
    tempo = Tempo.parse_header(-offset + timing.ITG_SYNC_BIAS, raw)
    music = os.path.join(outdir, "song.ogg")
    if y is None:
        y = decode(music)
    dur = len(y) / SR
    out = []

    def cmd(*extra):
        return (f'python3 stepgen.py --rechart --title "{title}" '
                f'--pack "{pack}" ' + " ".join(extra))

    fitq = grid_fit(y, tempo)

    # -- tempo ------------------------------------------------------------
    if tempo.constant:
        stored = tempo.segments[0][1]
        r = timing.resolve(music, stored)
        # Modulo one beat. A whole-beat difference is a deliberate --shift of
        # the bar phase, which moves no note relative to the audio; only a
        # fractional discrepancy means the chart is actually out of step.
        period = 60.0 / stored
        drift = (((r["offset"] - offset) + period / 2) % period - period / 2) * 1000
        if abs(drift) > 5.0:
            out.append((f"chart is {drift:+.0f}ms out of step with its own audio "
                        f"-- this should not happen, worth reporting",
                        cmd(f"--bpm-hint {stored:.2f}")))
        if fitq < POOR_FIT:
            best = None
            env = onset_envelope(y)
            t, s = pick_onsets(env)
            for mult in (2.0, 0.5, 1.5, 2.0 / 3.0):
                cand = stored * mult
                if not 55.0 <= cand <= 260.0:
                    continue
                try:
                    rr = timing.resolve(music, cand)
                except Exception:
                    continue
                q = grid_fit(y, Tempo(-rr["offset"] + timing.ITG_SYNC_BIAS,
                                      [(0.0, rr["bpm"])]))
                if q > fitq + RELATION_MARGIN and (best is None or q > best[0]):
                    best = (q, rr["bpm"])
            if best:
                out.append((f"only {fitq:.0%} of onsets land on the grid, but "
                            f"{best[1]:.2f} BPM would give {best[0]:.0%}",
                            cmd(f"--bpm-hint {best[1]:.2f}")))
            else:
                out.append((f"only {fitq:.0%} of onsets land on the grid and no "
                            f"related tempo fits better -- the song may change "
                            f"tempo, or have none a single number can describe",
                            f'python3 tap.py --title "{title}" --pack "{pack}"'))
    elif fitq < POOR_FIT:
        out.append((f"only {fitq:.0%} of onsets land on the grid despite a tempo "
                    f"map -- more change points may be needed", None))

    # -- bar phase --------------------------------------------------------
    phase = bar_phase(txt)
    if phase is not None and abs(phase) > 1e-6:
        note = ("this regenerates the chart, so the notes will differ"
                if abs(phase - round(phase)) < 1e-6 else
                "the first note is off-beat, so no whole shift lands it on the bar")
        out.append((f"the first note sits {phase:.2f} beats into its bar "
                    f"rather than on it ({note})",
                    cmd(f"--shift {int(round(phase))}") if
                    abs(phase - round(phase)) < 1e-6 else None))

    # -- unused audio -----------------------------------------------------
    nm = len([m for m in txt.split("#NOTES:")[1].split(";")[0].split(",")
              if m.strip()])
    tail = dur - tempo.t_of_beat(nm * 4)
    if tail > TAIL:
        head = float((re.search(r"^// stepgen-head: ([\d.]+)$", txt, re.M)
                      or [None, "0"])[1])
        end = head + dur
        out.append((f"{tail:.1f}s of audio past the end of the chart",
                    cmd(f"--cut {int(end)//60}:{int(end)%60:02d}")))

    return out, phase, fitq


def report(outdir, y=None, log=print):
    """Print the suggestions, if any. Returns (bar phase, grid fit)."""
    try:
        out, phase, fitq = suggest(outdir, y)
    except Exception as e:                     # never fail a build over advice
        log(f"  (diagnostics unavailable: {e})")
        return None, None
    if out:
        log("  suggestions:")
        for headline, command in out:
            log(f"    * {headline}")
            if command:
                log(f"        {command}")
    return phase, fitq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--songs-root", default=SONGS_ROOT)
    a = ap.parse_args()
    outdir = os.path.join(a.songs_root, a.pack, a.title)
    phase, fitq = report(outdir)
    if phase is not None:
        print(f"\n  bar phase {phase:.2f}   grid fit {fitq:.0%}")
    elif fitq is not None:
        print("  nothing worth flagging")


if __name__ == "__main__":
    main()
