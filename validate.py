#!/usr/bin/env python3
"""Validate the pipeline against hand-synced charts already in the library.

For each song with a single constant BPM, compare our measured BPM and beat-0
position against what the human stepartist wrote. This checks the analysis and
pins down the #OFFSET sign convention at the same time.
"""
import os, re, sys, random
import numpy as np
from analyze import decode, onset_envelope, refine
from drift import pick_onsets, fit
import paths

ROOT = paths.songs_root()


def parse(path):
    try:
        txt = open(path, encoding="utf-8", errors="replace").read().replace("\r", "")
    except OSError:
        return None
    def tag(name):
        m = re.search(rf"#{name}:(.*?);", txt, re.S)
        return m.group(1).strip() if m else None
    bpms, offset, music = tag("BPMS"), tag("OFFSET"), tag("MUSIC")
    if not (bpms and offset and music):
        return None
    entries = [e for e in bpms.split(",") if "=" in e]
    if len(entries) != 1:
        return None                      # skip variable-BPM songs
    try:
        bpm = float(entries[0].split("=")[1])
        off = float(offset)
    except ValueError:
        return None
    audio = os.path.join(os.path.dirname(path), music)
    if not os.path.exists(audio) or abs(off) < 0.01 or not (60 <= bpm <= 260):
        return None
    return bpm, off, audio


def main(n):
    cands = []
    for dirpath, _, files in os.walk(ROOT):
        for f in files:
            if f.lower().endswith((".sm", ".ssc")):
                p = parse(os.path.join(dirpath, f))
                if p:
                    cands.append(p)
    random.seed(7)
    random.shuffle(cands)

    print(f"{len(cands)} single-BPM songs available; testing {n}\n")
    print(f"{'chart BPM':>10} {'ours':>10} {'dBPM':>8} | "
          f"{'-#OFFSET':>9} {'our beat0':>10} {'diff ms':>8}  codec")
    print("-" * 72)

    dbpms, doffs = [], []
    by_codec = {}
    for bpm, off, audio in cands[:n]:
        try:
            y = decode(audio)
        except Exception:
            continue
        env = onset_envelope(y)
        b, t0, _ = refine(env, bpm)
        times, s = pick_onsets(env)
        if len(times) < 50:
            continue
        b, t0, res, used, tot = fit(times, s, b, t0)
        period = 60.0 / b
        ours = t0 % period
        # Compare against -offset, wrapped into the same beat window.
        theirs = (-off) % period
        d = (ours - theirs + period / 2) % period - period / 2
        codec = os.path.splitext(audio)[1].lower().lstrip(".")
        dbpms.append(b - bpm)
        doffs.append(d * 1000)
        by_codec.setdefault(codec, []).append(d * 1000)
        print(f"{bpm:10.3f} {b:10.3f} {b-bpm:+8.3f} | "
              f"{-off:9.4f} {ours:10.4f} {d*1000:+8.1f}  {codec}")

    if dbpms:
        print("-" * 72)
        print(f"BPM   : median error {np.median(np.abs(dbpms)):.4f}, "
              f"within 0.05 on {sum(abs(x)<0.05 for x in dbpms)}/{len(dbpms)}")
        print(f"OFFSET: median |error| {np.median(np.abs(doffs)):.1f} ms, "
              f"within 25ms on {sum(abs(x)<25 for x in doffs)}/{len(doffs)}")
        for c, v in sorted(by_codec.items()):
            print(f"        {c:>4}: n={len(v):<3} median {np.median(v):+7.1f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
