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
import paths

SONGS_ROOT = paths.songs_root()

# Below this share of onsets landing on the grid, the tempo is suspect. Healthy
# songs in this library sit at 85-96%; the two that were genuinely in the wrong
# tempo octave measured 42% and 48%.
POOR_FIT = 0.70
# A tempo near the stored one has to beat it by this much before it is worth
# mentioning. Ratios use timing.RELATIONS' own margins instead: those are not
# uniform on purpose, and borrowing one flat number for all of them had this
# file recommending a 3:2 alias for a song that plays correctly -- 82% against
# 70%, a clear win by this margin and short of the 0.15 that timing.py demands
# before it will rewrite a chart into a different pulse.
RELATION_MARGIN = 0.08
# Seconds of unused audio worth pointing out.
TAIL = 5.0

# -- windowed checks ---------------------------------------------------------
# A whole-song fit number hides two failure modes that both play as "off".
#
# A tempo that is merely *close* never clusters anywhere, but averages out to
# something unremarkable: one song shipped at 173.21 where 170 was right and
# measured 55% on-grid -- bad enough to feel wrong on a pad, not bad enough to
# look like a tempo error, and none of the RELATIONS above come near 1.9%.
#
# A spliced tail fits perfectly and then steps, and the average stays high:
# another song came back from a 1-second gap 48ms late, held that offset to
# the end, and still measured 92%. No single BPM can follow that.
WINDOW = 8.0
# A window needs this many onsets before its phase means anything. The quiet
# intro and the fade-out are where spurious steps come from -- six onsets
# scattered under a fade produced 38ms of apparent jump on two healthy songs.
MIN_ONSETS = 8
MIN_DB = -12.0
# Phase jump worth reporting, and how long it has to persist. A splice holds
# its new offset to the end of the song; noise does not.
STEP_MS = 30.0
STEP_HOLD = 2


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


def loudness_at(y, win=0.25):
    """Callable: dB relative to the song's peak at a given time."""
    w = int(SR * win)
    n = max(1, len(y) // w)
    rms = np.array([np.sqrt((y[i * w:(i + 1) * w] ** 2).mean()) for i in range(n)])
    db = 20 * np.log10(rms + 1e-12)
    db -= db.max()
    return lambda t: float(db[int(np.clip(t / win, 0, n - 1))])


def phase_windows(y, tempo):
    """Per-window (start, on-grid fraction, median phase in ms).

    Only windows loud enough and busy enough for their phase to mean
    something; the quiet intro and the fade-out are where spurious steps come
    from, and gating them out cleared two false splices off healthy songs.
    """
    t, _ = pick_onsets(onset_envelope(y))
    loud = loudness_at(y)
    out = []
    for w0 in np.arange(0, len(y) / SR, WINDOW):
        sel = (t >= w0) & (t < w0 + WINDOW)
        if int(sel.sum()) < MIN_ONSETS or loud(w0 + WINDOW / 2) < MIN_DB:
            continue
        b = tempo.beat_of_t(t[sel])
        f = (b * 4) % 1.0
        f = np.where(f > 0.5, f - 1.0, f)
        p16 = tempo.period_at_beat(b[0]) / 4
        out.append((float(w0), float((np.abs(f) < 0.25).mean()),
                    float(np.median(f)) * p16 * 1000))
    return out


def find_splice(wins):
    """(time, step in ms, before, after) of a phase jump that persists.

    Persistence is what separates a splice from a noisy window: a real one
    holds its new offset for the rest of the song.

    Both phases come back because which *side* is wrong decides whether there
    is a fix worth printing, and it is not always the later one.
    """
    for i in range(1, len(wins)):
        step = wins[i][2] - wins[i - 1][2]
        if abs(step) < STEP_MS:
            continue
        after = [w[2] for w in wins[i:i + STEP_HOLD]]
        if len(after) < STEP_HOLD:
            continue
        if all(abs(p - wins[i][2]) < STEP_MS for p in after):
            return wins[i][0], step, wins[i - 1][2], wins[i][2]
    return None


def local_tempo(y, music, tempo, fitq, span=0.06, steps=61):
    """Best tempo near the stored one, for an error too small to be a ratio.

    Nothing else looks here. resolve() only searches a couple of BPM around
    its seed, and every entry in timing.RELATIONS is a ratio, so a 2% error
    falls between them -- which is exactly where one song sat, shipped at
    173.21 where 170 was right.

    Candidates are ranked by phase-free coherence: the resultant length of
    the onsets wrapped at a 16th of the candidate. That needs no beat 0, so
    the whole sweep is arithmetic on the onset times, and only the winner
    costs a resolve.
    """
    t, _ = pick_onsets(onset_envelope(y))
    if len(t) < 20:
        return None

    def coherence(bpm):
        return float(abs(np.exp(2j * np.pi * t / (60.0 / bpm / 4)).mean()))

    base = coherence(tempo.bpm)
    ranked = sorted(((coherence(tempo.bpm * m), tempo.bpm * m)
                     for m in np.linspace(1 - span, 1 + span, steps)
                     if 55.0 <= tempo.bpm * m <= 260.0), reverse=True)
    if not ranked or ranked[0][0] < base * 1.5:
        return None
    rr = timing.resolve(music, ranked[0][1])
    q = grid_fit(y, Tempo(-rr["offset"] + timing.ITG_SYNC_BIAS,
                          [(0.0, rr["bpm"])]))
    return (q, rr["bpm"]) if q > fitq + RELATION_MARGIN else None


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
        # A stored --grid-scale means the notation was already settled by ear;
        # the tempo it implies is half or double what the onsets look like,
        # which is the whole point, so reporting that as an error just tells
        # the user to undo a decision they made deliberately.
        scaled = re.search(r"^// stepgen-gridscale: ", txt, re.M)
        if fitq < POOR_FIT and not scaled:
            best = None
            env = onset_envelope(y)
            t, s = pick_onsets(env)
            for mult, margin in timing.RELATIONS.items():
                cand = stored * mult
                if mult == 1.0 or not 55.0 <= cand <= 260.0:
                    continue
                try:
                    rr = timing.resolve(music, cand)
                except Exception:
                    continue
                q = grid_fit(y, Tempo(-rr["offset"] + timing.ITG_SYNC_BIAS,
                                      [(0.0, rr["bpm"])]))
                if q > fitq + margin and (best is None or q > best[0]):
                    best = (q, rr["bpm"])
            # Nothing related fits: try nearby before giving up. A tempo that
            # is merely close is not any of the ratios, and is the one error
            # that stays invisible in every other number here.
            if best is None:
                best = local_tempo(y, music, tempo, fitq)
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

    # -- a spliced section ------------------------------------------------
    # Checked whatever the whole-song fit says: the one that prompted this
    # measured 92% and was unplayable for its last minute.
    spl = find_splice(phase_windows(y, tempo))
    if spl:
        at, step, before, after = spl
        where = f"{int(at)//60}:{int(at)%60:02d}"
        head = float((re.search(r"^// stepgen-head: ([\d.]+)$", txt, re.M)
                      or [None, "0"])[1])
        command = None
        # Only the side that disagrees with beat 0 needs correcting, and it is
        # not always the later one. Where the music before the jump was on the
        # grid, everything after it is displaced and a short slow segment
        # across the join pulls the rest of the song along. Where the music
        # *after* is the part that fits, the intro is the odd one out -- the
        # correction goes the other way, over a span this cannot infer, and
        # printing the same command would shift a correct chart by the width
        # of the error.
        if abs(before) < abs(after):
            span = 2.0
            bpm0 = tempo.bpm_at_beat(tempo.beat_of_t(at))
            slowed = bpm0 * (1 - (step / 1000.0) / span)
            t0, t1 = at - span + head, at + head
            if 55.0 <= slowed <= 260.0 and t0 > 0:
                command = cmd(
                    f'--bpms "0:00={tempo.segments[0][1]:.4f}, '
                    f'{int(t0)//60}:{int(t0)%60:02d}={slowed:.2f}, '
                    f'{int(t1)//60}:{int(t1)%60:02d}={bpm0:.4f}"')
            out.append((f"the music steps {step:+.0f}ms out of phase at {where} "
                        f"and stays there -- a gap or an edit, which no single "
                        f"tempo can follow", command))
        else:
            out.append((f"the {at:.0f}s before {where} sit {before:+.0f}ms off "
                        f"the grid while the rest of the song fits -- an intro "
                        f"recorded or edited apart from the body. Only worth "
                        f"chasing if it carries steps", None))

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
