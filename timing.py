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


def resolve(path, bpm_hint=None):
    y = decode(path)
    dur = len(y) / 22050
    env = onset_envelope(y)

    # Beat-level phase from the comb filter. refine() only searches a couple
    # of BPM either side of its seed, so without a hint the tempo has to come
    # from autocorrelation first -- seeding it with a default would simply
    # never find a fast song.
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

    times, strengths = pick_onsets(env)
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
