#!/usr/bin/env python3
"""Propose section boundaries for a built song, ready to label by hand.

    python3 sections.py --title "Mela!" --pack "@Inggo's OGs"

Prints where the music changes, with enough context to tell what each part
is, then a --sections string to paste and edit. Automatic detection stays
the default; this is for songs where acoustics mislead it -- a chorus that
strips its instruments out, or a pre-chorus as loud as the chorus it feeds.

Times are given in whole seconds on purpose. Section starts snap to the
nearest measure, and a measure runs well over a second, so more precision
than this changes nothing.
"""
import argparse, os, re
import numpy as np

import chart, structure, timing
from tempo import Tempo
from analyze import decode, SR
import paths

SONGS_ROOT = paths.songs_root()


def mmss(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def shq(s):
    """Quote for an interactive shell.

    Song titles and pack names break shells in opposite directions: an
    apostrophe ("@Inggo's OGs") cannot sit in single quotes, and a bang
    ("Mela!") triggers zsh history expansion inside double quotes, leaving
    the shell waiting at a continuation prompt having run nothing at all.
    """
    if "'" not in s:
        return f"'{s}'"
    if "!" not in s:
        return f'"{s}"'
    return "'" + s.replace("'", "'\\''") + "'"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--songs-root", default=SONGS_ROOT)
    a = ap.parse_args()

    outdir = os.path.join(a.songs_root, a.pack, a.title)
    ssc = os.path.join(outdir, "song.ssc")
    if not os.path.exists(ssc):
        raise SystemExit(f"no song.ssc in {outdir}")
    txt = open(ssc, encoding="utf-8").read().replace("\r", "")
    offset = float(re.search(r"#OFFSET:(-?[\d.]+);", txt).group(1))
    # Through Tempo, not a regex for one entry: a song with a tempo map has
    # several, and this crashed outright on the first one that did.
    tempo = Tempo.parse_header(-offset + timing.ITG_SYNC_BIAS,
                               re.search(r"#BPMS:([^;]*);", txt).group(1))
    hm = re.search(r"^// stepgen-head: ([\d.]+)$", txt, re.M)
    head = float(hm.group(1)) if hm else 0.0

    # Say something before the slow part. All the analysis runs before the
    # table can be printed, and several seconds of blank screen is
    # indistinguishable from a hang.
    step = lambda s: print(s, end="", flush=True)
    step(f"{a.title}: reading audio")
    y = decode(os.path.join(outdir, "song.ogg"))
    step(f" ({len(y)/SR:.0f}s)... onsets")
    grid = chart.build_grid(y, tempo, len(y) / SR)
    M = grid["measures"]
    act = chart.activity(grid)
    loud = grid["loudness"].reshape(M, chart.ROWS_PER_MEASURE).max(axis=1)
    step("... sections")
    _, secs = structure.sections(y, tempo, M, loud, act)
    step("... done\n")

    bars = tempo.t_of_beat(4) - tempo.t_of_beat(0)
    print(f"\n{a.title}  --  {tempo.header()} BPM, {M} measures, "
          f"1 measure = {bars:.2f}s"
          + ("" if tempo.constant else "  (at the opening tempo)"))
    if head:
        print(f"  ({head:.2f}s of silence trimmed from the front; 'source' "
              f"is the original video's clock)")
    print()
    print(f"  {'#':>2} {'bar':>5} {'source':>7} {'in game':>8} {'len':>6} {'loud':>6} "
          f"{'busy':>6} {'recurs':>7}  guess")
    print("  " + "-" * 62)

    guesses = []
    for i, s in enumerate(secs):
        st = tempo.t_of_beat(4 * s["start"])
        ln = tempo.t_of_beat(4 * s["end"]) - st
        db = loud[s["start"]:s["end"]].mean()
        bz = act[s["start"]:s["end"]].mean()
        rc = int(s["repeat"])
        # A rough hint only -- the whole point of this script is that these
        # guesses are the part that goes wrong.
        if i == 0 and db < loud.mean() - 1.0:
            g = "intro"
        elif rc >= 3 and db >= loud.mean():
            g = "chorus"
        elif rc >= 3:
            g = "verse"
        elif db < loud.mean() - 1.5:
            g = "break"
        elif i == len(secs) - 1:
            g = "outro"
        else:
            g = "verse"
        guesses.append((st + head, g))
        print(f"  {i:>2} {s['start']:>5} {mmss(st+head):>7} {mmss(st):>8} {ln:5.0f}s "
              f"{db:6.1f} {bz:6.2f} {rc:>7}  {g}")

    # Emitted on the source clock, which is what --sections expects.
    spec = ", ".join(f"{mmss(t)}={g}" for t, g in guesses)
    here = os.path.dirname(os.path.abspath(__file__))
    short = ", ".join(g for _, g in guesses)
    print(f"\n  roles: {', '.join(sorted(set(structure.ROLE_DENSITY)))}")
    print("\n  edit the roles, then paste this whole command:\n")
    print(f"    python3 {shq(os.path.join(here, 'stepgen.py'))[1:-1]} --rechart \\")
    print(f"      --title {shq(a.title)} --pack {shq(a.pack)} \\")
    print(f"      --sections {shq(short)}\n")
    print("  roles map to the sections above in order. To pin them to times "
          "instead:\n")
    print(f"      --sections {shq(spec)}\n")


if __name__ == "__main__":
    main()
