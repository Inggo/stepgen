#!/usr/bin/env python3
"""Full timing pipeline: BPM, beat 0, and the #OFFSET to write.

The regression fit pins the 16th-note grid tightly but is blind to which
16th is the downbeat -- all four sub-positions fit equally well. So the
comb filter picks the beat phase and the fit only polishes within it.
"""
import sys
import numpy as np
from analyze import decode, onset_envelope, refine, coarse_tempo
from drift import pick_onsets, fit
from octave import resolve_octave

# Charts are conventionally synced ~9ms early for cabinet audio latency;
# measured at +8.1ms median against 18 ogg-backed charts in this library.
ITG_SYNC_BIAS = 0.008


# Tempo relations to test once the comb filter has settled, and how decisively
# each must beat the base tempo to be adopted.
#
# 3:2 and 2:3 are the unfamiliar ones, and they are what a shuffle or a
# triplet-flavoured groove looks like to an autocorrelation -- the alias is
# perfectly self-consistent, just two thirds of the real tempo. Two songs
# shipped that way (113.33 for a true 170, 99.95 for a true 150) and played
# off-beat end to end. A 3:2 mistake rewrites the whole chart, so it must earn
# its place.
# Halving and doubling are cheap to accept: the two readings describe the same
# pulse, so picking the better-fitting one costs nothing if it is wrong. A 3:2
# is a different pulse entirely and a mistake there rewrites the whole chart,
# so it has to earn it. Day And Night shipped at 184 where 92 fits 8 points
# better -- its 8ths were 163ms, which is most of why it played as impossible.
RELATIONS = {1.0: 0.0, 2.0: 0.05, 0.5: 0.05, 1.5: 0.15, 2.0 / 3.0: 0.15}
BPM_RANGE = (55.0, 260.0)


def _grid_fit(env, times, strengths, cand):
    """Refine to `cand` and report what fraction of onsets land on its grid."""
    try:
        rb, rt0, _ = refine(env, cand)
        _, _, _, used, total = fit(times, strengths, rb, rt0)
    except Exception:
        return None
    return (used / total, rb, rt0) if total else None


def _best_relation(env, times, strengths, bpm, t0):
    """Pick among related tempos by how well the onsets land on the grid.

    The comb filter cannot separate these -- every relation scores well on a
    signal that contains all of them. What does separate them is the fraction
    of onsets falling on a 16th of the candidate: the true tempo caught 89%
    where its 2:3 alias caught 42%.

    A relation is only adopted when it wins by its margin (see RELATIONS),
    because the measure is not neutral between them. Doubling the tempo halves
    the grid spacing *and* the tolerance, so the two effects very nearly cancel
    and an exact octave often scores identically -- one song tied at 85% both
    ways, and breaking that tie on residual alone silently doubled a tempo that
    was already right. A tie therefore keeps the base; only a clear win moves
    it.
    """
    base = _grid_fit(env, times, strengths, bpm)
    if base is None:
        return bpm, t0
    best = base
    for mult, margin in RELATIONS.items():
        cand = bpm * mult
        if mult == 1.0 or not BPM_RANGE[0] <= cand <= BPM_RANGE[1]:
            continue
        alt = _grid_fit(env, times, strengths, cand)
        if alt and alt[0] > base[0] + margin and alt[0] > best[0]:
            best = alt
    return best[1], best[2]


def resolve(path, bpm_hint=None):
    y = decode(path)
    dur = len(y) / 22050
    env = onset_envelope(y)

    # Beat-level phase from the comb filter. refine() only searches a couple
    # of BPM either side of its seed, so without a hint the tempo has to come
    # from autocorrelation first -- seeding it with a default would simply
    # never find a fast song.
    times, strengths = pick_onsets(env)

    if bpm_hint:
        comb_bpm, comb_t0, _ = refine(env, bpm_hint)
    else:
        peaks = coarse_tempo(env)
        rough_bpm, rough_t0, rough_fit = refine(env, peaks[0][0])
        settled, _ = resolve_octave(env, rough_bpm, rough_t0)
        comb_bpm, comb_t0, comb_fit = refine(env, settled)
        # resolve_octave decides by offbeat energy alone, which cannot tell a
        # busy 8th-note groove from a half-time beat. Never let it override a
        # tempo that actually fits better -- it doubled Bubblin' from a
        # correct 99 to 198, and every chart built on that was wrong.
        if comb_fit < rough_fit:
            comb_bpm, comb_t0, comb_fit = rough_bpm, rough_t0, rough_fit
        comb_bpm, comb_t0 = _best_relation(env, times, strengths,
                                           comb_bpm, comb_t0)
    bpm, t0, res, used, total = fit(times, strengths, comb_bpm, comb_t0)

    # Snap to whichever 16th agrees with the comb filter's beat phase.
    sixteenth = 60.0 / bpm / 4
    t0 += round((comb_t0 - t0) / sixteenth) * sixteenth
    period = 60.0 / bpm
    beat0 = t0 % period

    return {
        "duration": dur, "bpm": bpm, "beat0": beat0,
        "offset": -(beat0 - ITG_SYNC_BIAS),
        "resid_ms": res.std() * 1000, "used": used, "total": total,
        "comb_beat0": comb_t0 % period, "snap_ms": (beat0 - comb_t0 % period) * 1000,
    }


if __name__ == "__main__":
    for i in range(1, len(sys.argv), 2):
        path, hint = sys.argv[i], float(sys.argv[i + 1])
        r = resolve(path, hint)
        print(f"\n=== {path.split('/')[-1]}")
        print(f"  duration    {r['duration']:.3f}s")
        print(f"  BPM         {r['bpm']:.4f}")
        print(f"  beat 0      {r['beat0']:.4f}s   "
              f"(comb said {r['comb_beat0']:.4f}s, snap {r['snap_ms']:+.1f}ms)")
        print(f"  #OFFSET:    {r['offset']:.4f}   (incl. {ITG_SYNC_BIAS*1000:.0f}ms ITG bias)")
        print(f"  fit quality {r['used']}/{r['total']} onsets on-grid, "
              f"residual sd {r['resid_ms']:.1f}ms")
