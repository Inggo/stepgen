#!/usr/bin/env python3
"""Build a complete ITGMania song folder from a YouTube URL or a local file.

    stepgen.py --url https://youtu.be/ID --title "Song" --artist "Someone" \
               --pack "My Pack"

Produces song.ogg, song.ssc with five difficulties, banner/background/jacket
artwork, and a trimmed background video. Timing is measured, not guessed --
see timing.py and the calibration notes in calib.py.
"""
import argparse, glob, os, re, subprocess, sys, tempfile
import numpy as np

from analyze import decode, onset_envelope, SR
from drift import pick_onsets
import timing, chart, holds, assets

SONGS_ROOT = "/home/inggo/itgmania/Songs"
CACHE = os.path.expanduser("~/.itgmania/Cache/Songs")

SSC_HEADER = """#VERSION:0.83;
#TITLE:{title};
#SUBTITLE:;
#ARTIST:{artist};
#TITLETRANSLIT:{titletranslit};
#SUBTITLETRANSLIT:;
#ARTISTTRANSLIT:{artisttranslit};
#GENRE:;
#ORIGIN:;
#CREDIT:{credit};
#BANNER:{banner};
#BACKGROUND:{background};
#PREVIEWVID:;
#JACKET:{jacket};
#CDIMAGE:;
#DISCIMAGE:;
#LYRICSPATH:;
#CDTITLE:;
#MUSIC:{music};
#OFFSET:{offset:.4f};
#SAMPLESTART:{samplestart:.3f};
#SAMPLELENGTH:{samplelength:.3f};
#SELECTABLE:YES;
#BPMS:0.000={bpm:.4f};
#STOPS:;
#DELAYS:;
#WARPS:;
#TIMESIGNATURES:0.000=4=4;
#TICKCOUNTS:0.000=4;
#COMBOS:0.000=1;
#SPEEDS:0.000=1.000=0.000=0;
#SCROLLS:0.000=1.000;
#FAKES:;
#LABELS:0.000=Song Start;
#BGCHANGES:{bgchanges};
"""

CHART_BLOCK = """
//--------------- dance-single - {name} ----------------
#NOTEDATA:;
#CHARTNAME:{name};
#STEPSTYPE:dance-single;
#DESCRIPTION:{name};
#CHARTSTYLE:;
#DIFFICULTY:{name};
#METER:{meter};
#RADARVALUES:0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;
#CREDIT:{credit};
#NOTES:
{notes}
;
"""

SAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Seconds of fade after a --cut, so the song tapers instead of stopping dead.
CUT_FADE = 2.0


def parse_time(s):
    """'2:22' -> 142.0, '142' -> 142.0, '1:02:03' -> 3723.0"""
    parts = str(s).split(":")
    try:
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
    except ValueError:
        raise SystemExit(f"could not read a time from {s!r} (try 2:22 or 142)")


def safe_name(s):
    """Folder name that survives both ext4 and the Windows-shaped assumptions
    baked into a lot of StepMania tooling."""
    return SAFE.sub("_", s).strip().rstrip(".")


def download(url, workdir, want_video=True):
    """Fetch media + thumbnail. Returns (media_path, thumbnail_path).

    With want_video off this pulls audio only, which is a much smaller
    download -- a music video is typically 50-100x the size of its audio.
    """
    cmd = ["yt-dlp", "-o", os.path.join(workdir, "%(id)s.%(ext)s"),
           "--write-thumbnail", "--convert-thumbnails", "png",
           "--no-playlist"]
    if want_video:
        # Cap the download at 1080p. Plain "bv*" grabs the best available,
        # which is 4K60 on a lot of music videos -- a slow download followed
        # by a very slow downscale, for a background nobody watches at that
        # resolution.
        cmd += ["-f", "bv*[height<=1080]+ba/bv*+ba/b",
                "--merge-output-format", "mp4"]
    else:
        cmd += ["-f", "ba/b"]
    subprocess.run(cmd + [url], check=True, stdin=subprocess.DEVNULL)

    media = [f for f in glob.glob(os.path.join(workdir, "*"))
             if not f.endswith(".png")]
    thumbs = glob.glob(os.path.join(workdir, "*.png"))
    if not media:
        raise SystemExit("download produced no media file")
    return media[0], (thumbs[0] if thumbs else None)


def music_bounds(y, floor_db=40.0, win=0.25):
    """First and last window within floor_db of the loudest part."""
    w = int(SR * win)
    n = len(y) // w
    rms = np.array([np.sqrt((y[i * w:(i + 1) * w] ** 2).mean()) for i in range(n)])
    db = 20 * np.log10(rms + 1e-12)
    live = np.where(db > db.max() - floor_db)[0]
    return live[0] * win, (live[-1] + 1) * win


def clear_cache(pack, song):
    """ITGMania caches parsed song data and does not notice a rewritten .ssc,
    so a rebuild silently appears to do nothing without this."""
    entry = os.path.join(CACHE, f"Songs_{pack}_{song}")
    if os.path.exists(entry):
        os.remove(entry)
        return True
    return False


def build(audio_src, outdir, title, artist, *, bpm_hint=None, video_src=None,
          art_src=None, titletranslit="", artisttranslit="", credit="stepgen",
          lead_in=1.2, tail=2.0, cut=None, sections=None, starts_at=None,
          source=None, normalize=True, quiet=False):
    os.makedirs(outdir, exist_ok=True)
    log = (lambda *a: None) if quiet else print

    log("  timing...")
    r = timing.resolve(audio_src, bpm_hint)
    bpm, beat0, period = r["bpm"], r["beat0"], 60.0 / r["bpm"]

    y = decode(audio_src)
    m_start, m_end = music_bounds(y)

    # Trim a whole number of beats off the head so beat 0 survives untouched.
    nbeats = max(0, int(round((m_start - lead_in) / period)))
    head = nbeats * period
    end = min(len(y) / SR, m_end + tail)

    # --cut is given on the source timeline, which is what the user sees on
    # YouTube. Land it on a measure boundary so the chart does not stop
    # mid-phrase, then let the audio run on a little further to fade under.
    dur = chart_dur = end - head
    fade_at = None
    if cut is not None:
        dur = chart_dur = max(period * 4, min(dur, cut - head))
        nmeas = max(1, int((chart_dur - beat0) / period // 4))
        chart_dur = beat0 + nmeas * 4 * period
        fade_at = chart_dur
        dur = min(len(y) / SR - head, chart_dur + CUT_FADE)

    music = "song.ogg"
    filters = []
    if fade_at is not None:
        filters.append(f"afade=t=out:st={fade_at:.4f}:d={CUT_FADE:.4f}")

    if normalize:
        log("  measuring loudness...")
        stats = assets.measure_loudness(
            audio_src, ["-ss", f"{head:.6f}", "-t", f"{dur:.6f}"], filters)
        if stats:
            log(f"    {float(stats['input_i']):+.1f} LUFS, "
                f"{float(stats['input_tp']):+.1f} dBTP -> "
                f"{assets.TARGET_LUFS:.1f} LUFS")
        filters.append(assets.normalize_filter(stats))

    log("  audio...")
    # -vn is essential, not tidiness: when the source is a video file, ffmpeg
    # will happily map its video stream into the Ogg container and re-encode
    # it to Theora, which takes many minutes and bloats the file.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", audio_src, "-vn",
           "-ss", f"{head:.6f}", "-t", f"{dur:.6f}"]
    if filters:
        cmd += ["-af", ",".join(filters)]
    cmd += ["-c:a", "libvorbis", "-q:a", "6", "-ar", "44100",
            os.path.join(outdir, music)]
    subprocess.run(cmd, check=True)

    art = assets.artwork(art_src, outdir) if art_src else {}
    if art:
        log(f"  artwork: {', '.join(sorted(art.values()))}")

    bgchanges = ""
    if video_src:
        log("  video...")
        vid = assets.video(video_src, outdir, head, dur)
        bgchanges = f"0.000={vid}=1.000=0=0=1====="

    # Re-measure beat 0 on the file that actually ships, not on the source.
    #
    # The trim, the filter chain and the Vorbis round trip each move the signal
    # by a few milliseconds -- measured at +8.4ms for a bare trim-and-encode and
    # +13ms with the limiter in front of it, and it varies with the source's own
    # codec. Timing the source instead leaves every chart that much out of step
    # with its own audio, and worse, makes the note-selection grid sample the
    # onset envelope off its peaks: one song lost 57% of its notes that way.
    #
    # The tempo cannot drift here, so it is pinned as the hint; only the phase
    # is being recovered.
    log("  re-timing against the encoded audio...")
    enc = timing.resolve(os.path.join(outdir, music), bpm)
    shift = (enc["beat0"] - beat0) * 1000
    beat0 = enc["beat0"]
    log(f"    beat 0 moved {shift:+.1f}ms by encoding; using the encoded value")

    log("  charts...")
    yt = decode(os.path.join(outdir, music))
    env = onset_envelope(yt)
    onsets, _ = pick_onsets(env)
    sustains = holds.find(yt, onsets, env, bpm, beat0)
    grid, charts = chart.generate(yt, bpm, beat0, chart_dur,
                                  sustains=sustains, sections=sections,
                                  head=head, starts_at=starts_at)

    samplestart = beat0 + int(grid["measures"] * 0.35) * 4 * period
    ssc = SSC_HEADER.format(
        title=title, artist=artist, titletranslit=titletranslit,
        artisttranslit=artisttranslit, credit=credit, music=music,
        banner=art.get("banner", ""), background=art.get("bg", ""),
        jacket=art.get("jacket", ""), offset=enc["offset"],
        samplestart=samplestart, samplelength=30.0, bpm=bpm,
        bgchanges=bgchanges)
    # Seconds trimmed off the front. Recorded so section times can be given
    # on the source timeline -- what you read off YouTube -- rather than the
    # shipped file's, which starts partway in.
    ssc += f"// stepgen-head: {head:.3f}\n"
    if source:
        # Where the audio came from. A comment rather than #ORIGIN so the game
        # never shows it, and so it survives every later --rechart untouched.
        ssc += f"// stepgen-source: {source}\n"
    if starts_at is not None:
        ssc += f"// stepgen-startsat: {starts_at:.3f}\n"
    if grid.get("sections_spec"):
        # Kept in the file so --rechart does not silently lose it, and stored
        # resolved to times so it cannot drift if boundary detection changes.
        ssc += f"// stepgen-sections: {grid['sections_spec']}\n"
    for tier, notes, _ in charts:
        ssc += CHART_BLOCK.format(name=tier.name, meter=tier.meter,
                                  credit=credit, notes=notes)
    with open(os.path.join(outdir, "song.ssc"), "w", encoding="utf-8") as f:
        f.write(ssc)

    pack = os.path.basename(os.path.dirname(outdir))
    cleared = clear_cache(pack, os.path.basename(outdir))

    log(f"    trimmed {head:.2f}s head ({nbeats} beats) + "
        f"{len(y)/SR - end:.2f}s tail -> {dur:.1f}s"
        + (f"  (cut at {chart_dur:.1f}s + {CUT_FADE:.0f}s fade)"
           if fade_at is not None else ""))
    log(f"    {bpm:.4f} BPM  #OFFSET:{enc['offset']:.4f}  "
        f"{grid['measures']} measures  ({len(sustains)} sustains found)")
    log(f"    cache entry {'cleared' if cleared else 'not present'}")
    for tier, _, s in charts:
        log(f"      {tier.name:<10} meter {tier.meter:>2}  "
            f"{s['notes']:>5} notes  {s['jumps']:>4} jumps  "
            f"{s['holds']:>3} holds  {s['nps']:.2f} nps "
            f"(peak {s['peak_nps']:.1f})")
    return charts


def renormalize(outdir, quiet=False):
    """Bring an already-built song.ogg to the loudness target, in place.

    Rebuilding from source would avoid a second Vorbis generation, but the
    source is often gone -- a --url build downloads to a temp directory and
    cleans it up. For what is essentially a gain change the extra encode is
    a fair trade for being able to fix a song at all.
    """
    log = (lambda *a: None) if quiet else print
    music = os.path.join(outdir, "song.ogg")
    if not os.path.exists(music):
        raise SystemExit(f"no song.ogg in {outdir}")

    stats = assets.measure_loudness(music)
    if not stats:
        raise SystemExit("could not measure loudness")
    before = float(stats["input_i"])
    peak = float(stats["input_tp"])
    # Loudness alone is not enough to call it done: a song can sit on target
    # and still decode above full scale, which is what the limiter is for.
    if abs(before - assets.TARGET_LUFS) < 0.3 and peak <= assets.TARGET_TP:
        log(f"  {before:+.1f} LUFS, {peak:+.1f} dBTP, already on target")
        return

    tmp = music + ".tmp.ogg"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", music, "-vn",
         "-af", assets.normalize_filter(stats),
         "-c:a", "libvorbis", "-q:a", "6", "-ar", "44100", tmp],
        check=True, stdin=subprocess.DEVNULL)
    os.replace(tmp, music)

    after = assets.measure_loudness(music)
    log(f"  {before:+.1f} -> {float(after['input_i']):+.1f} LUFS  "
        f"(peak {float(stats['input_tp']):+.1f} -> "
        f"{float(after['input_tp']):+.1f} dBTP)")


def rechart(outdir, sections=None, starts_at=None, source=None,
            bpm_hint=None, quiet=False):
    """Regenerate only the charts, reusing everything already in the folder.

    Skips the download, transcode, artwork and video re-encode -- all of
    which are unchanged when only the charting logic has moved. Timing comes
    straight out of the existing .ssc, so a --bpm-hint or --cut decided
    earlier is preserved exactly.
    """
    log = (lambda *a: None) if quiet else print
    path = os.path.join(outdir, "song.ssc")
    if not os.path.exists(path):
        raise SystemExit(f"no song.ssc in {outdir}")
    txt = open(path, encoding="utf-8").read().replace("\r", "")

    bpm = float(re.search(r"#BPMS:0\.000=([\d.]+);", txt).group(1))
    offset = float(re.search(r"#OFFSET:(-?[\d.]+);", txt).group(1))
    beat0 = -offset + timing.ITG_SYNC_BIAS
    period = 60.0 / bpm

    header = txt.split("#NOTEDATA:;")[0]
    header = header.rsplit("//---------------", 1)[0].rstrip() + "\n"

    # Carry forward section labels unless new ones are supplied.
    kept = re.search(r"^// stepgen-sections: (.*)$", txt, re.M)
    if sections is not None:
        # An explicit --sections replaces whatever is stored, and an empty
        # one clears it, returning the song to automatic detection. Testing
        # truthiness here instead would make --sections '' silently keep the
        # old labels.
        sections = sections or None
    elif kept:
        sections = kept.group(1).strip()
    # Same carry-forward for the two other stored settings.
    if starts_at is None:
        m = re.search(r"^// stepgen-startsat: ([\d.]+)$", txt, re.M)
        starts_at = float(m.group(1)) if m else None
    elif starts_at < 0:
        starts_at = None            # --starts-at '' clears it
    if source is None:
        m = re.search(r"^// stepgen-source: (.*)$", txt, re.M)
        source = m.group(1).strip() if m else None
    # Strip unconditionally: these are written back below, so leaving the old
    # ones in place appended a duplicate on every rebuild. One song had
    # collected nine section lines.
    header = re.sub(r"^// stepgen-(sections|startsat|source): .*\n?", "",
                    header, flags=re.M).rstrip() + "\n"
    hm = re.search(r"^// stepgen-head: ([\d.]+)$", txt, re.M)
    head = float(hm.group(1)) if hm else 0.0

    # Measure count from the existing chart, so a --cut survives the rebuild.
    body = txt.split("#NOTES:")[1].split(";")[0]
    measures = len([m for m in body.split(",") if m.strip()])

    music = os.path.join(outdir, "song.ogg")

    if bpm_hint:
        # Re-derive the tempo, and with it beat 0, from the shipped audio.
        # Without this a wrong tempo octave could only be corrected by
        # rebuilding from source, which means having the source. Measured on
        # song.ogg rather than on anything upstream, so the result is in step
        # with the file the chart will actually play against.
        end = beat0 + measures * 4 * period      # where the chart stops today
        enc = timing.resolve(music, bpm_hint)
        bpm, offset = enc["bpm"], enc["offset"]
        beat0, period = -offset + timing.ITG_SYNC_BIAS, 60.0 / bpm
        # Keep the same end time so a --cut decided earlier still holds.
        measures = max(1, int((end - beat0) / (4 * period)))
        header = re.sub(r"#BPMS:0\.000=[\d.]+;", f"#BPMS:0.000={bpm:.4f};",
                        header)
        header = re.sub(r"#OFFSET:-?[\d.]+;", f"#OFFSET:{offset:.4f};", header)
        log(f"  re-timed to {bpm:.4f} BPM  #OFFSET:{offset:.4f}  "
            f"{measures} measures")

    y = decode(music)
    env = onset_envelope(y)
    onsets, _ = pick_onsets(env)
    sustains = holds.find(y, onsets, env, bpm, beat0)
    grid, charts = chart.generate(y, bpm, beat0,
                                  beat0 + measures * 4 * period,
                                  sustains=sustains, sections=sections,
                                  head=head, starts_at=starts_at)

    out = header
    if source:
        out += f"// stepgen-source: {source}\n"
    if starts_at is not None:
        out += f"// stepgen-startsat: {starts_at:.3f}\n"
    if grid.get("sections_spec"):
        out += f"// stepgen-sections: {grid['sections_spec']}\n"
    credit = (re.search(r"#CREDIT:([^;]*);", txt) or [None, "stepgen"])[1]
    for tier, notes, _ in charts:
        out += CHART_BLOCK.format(name=tier.name, meter=tier.meter,
                                  credit=credit, notes=notes)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(out)

    pack = os.path.basename(os.path.dirname(outdir))
    cleared = clear_cache(pack, os.path.basename(outdir))
    log(f"  {bpm:.4f} BPM  #OFFSET:{offset:.4f}  {grid['measures']} measures  "
        f"({len(sustains)} sustains)")
    log(f"  cache entry {'cleared' if cleared else 'not present'}")
    for tier, _, s in charts:
        log(f"    {tier.name:<10} meter {tier.meter:>2}  "
            f"{s['notes']:>5} notes  {s['jumps']:>4} jumps  "
            f"{s['holds']:>3} holds  {s['nps']:.2f} nps "
            f"(peak {s['peak_nps']:.1f})")
    return charts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--url", help="YouTube URL; downloads audio, video and art")
    src.add_argument("--audio", help="local audio or video file")
    src.add_argument("--rechart", action="store_true",
                     help="regenerate charts only, reusing the audio, artwork "
                          "and video already in the song folder")
    ap.add_argument("--video", help="background video (with --audio)")
    ap.add_argument("--art", help="artwork source image (with --audio)")
    ap.add_argument("--title", required=True)
    ap.add_argument("--artist", default="")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--titletranslit", "--titletrans", "--titletl",
                    dest="titletranslit", default="",
                    help="romanised title, used by ITGMania for sorting and "
                         "searching when #TITLE is not Latin script")
    ap.add_argument("--artisttranslit", "--artisttrans", "--artisttl",
                    dest="artisttranslit", default="",
                    help="romanised artist, same purpose")
    ap.add_argument("--bpm-hint", type=float, default=None,
                    help="rough BPM; helps the tempo search pick the right octave")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="skip loudness normalisation")
    ap.add_argument("--renormalize", action="store_true",
                    help="re-encode an existing song.ogg to the loudness "
                         "target, without rebuilding anything else")
    ap.add_argument("--sections", default=None,
                    help='optional section starts and roles, e.g. '
                         '"0:00=chorus, 0:14=verse, 0:42=prechorus". Use '
                         'sections.py to get a template. Whole seconds are '
                         'enough; starts snap to the nearest measure')
    ap.add_argument("--starts-at", "--startsat", "--silence-until",
                    "--silenceuntil", dest="starts_at", default=None,
                    help="when the song proper begins, e.g. 0:25 or 25. "
                         "Nothing is charted before it -- for a label sting, "
                         "a spoken intro or any lead-in that is audible but "
                         "has nothing to step to")
    ap.add_argument("--source", default=None,
                    help="record where the audio came from (a URL or note). "
                         "Stored as a comment in song.ssc, which the game "
                         "ignores; set it on an existing song with --rechart")
    ap.add_argument("--cut", default=None,
                    help="end the song early, e.g. 2:22 or 142. Snapped to a "
                         "measure boundary and faded out")
    ap.add_argument("--songs-root", default=SONGS_ROOT)
    ap.add_argument("--novideo", "--no-video", dest="novideo",
                    action="store_true",
                    help="skip the background video; with --url, skips "
                         "downloading it at all")
    args = ap.parse_args()

    outdir = os.path.join(args.songs_root, safe_name(args.pack),
                          safe_name(args.title))
    print(f"{args.title} -> {outdir}")

    if args.renormalize:
        renormalize(outdir)
        clear_cache(safe_name(args.pack), safe_name(args.title))
        print("  done. Restart ITGMania to pick it up.")
        return
    if args.rechart:
        # An empty --starts-at clears a stored one; -1 is the sentinel for
        # "cleared" so None can keep meaning "not supplied".
        rechart(outdir, sections=args.sections, source=args.source,
                bpm_hint=args.bpm_hint,
                starts_at=(None if args.starts_at is None else
                           (-1.0 if args.starts_at == "" else
                            parse_time(args.starts_at))))
        print("  done. Restart ITGMania to pick it up.")
        return
    if not (args.url or args.audio):
        raise SystemExit("need one of --url, --audio, --rechart or "
                         "--renormalize")
    if not args.artist:
        raise SystemExit("--artist is required when building a new song")

    tmp = None
    audio, video, art = args.audio, args.video, args.art
    try:
        if args.url:
            tmp = tempfile.mkdtemp(prefix="stepgen-")
            print(f"  downloading{' (audio only)' if args.novideo else ''}...")
            audio, art = download(args.url, tmp, want_video=not args.novideo)
            video = None if args.novideo else audio
        if args.novideo:
            video = None
        build(audio, outdir, args.title, args.artist, bpm_hint=args.bpm_hint,
              video_src=video, art_src=art,
              cut=parse_time(args.cut) if args.cut else None,
              sections=args.sections,
              starts_at=parse_time(args.starts_at) if args.starts_at else None,
              source=args.source or args.url,
              titletranslit=args.titletranslit,
              artisttranslit=args.artisttranslit)
    finally:
        if tmp:
            subprocess.run(["rm", "-rf", tmp], check=False)
    print("  done. Restart ITGMania to pick it up.")


if __name__ == "__main__":
    main()
