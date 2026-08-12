#!/usr/bin/env python3
"""Banner, background, jacket and background video for a song folder.

The video is trimmed with exactly the same head/length as the audio -- if it
is not, the background drifts out of sync with the song.
"""
import os, shutil, subprocess
from PIL import Image, ImageFilter

BANNER = (418, 164)      # ITG song-wheel banner
BACKGROUND = (1280, 720)
JACKET = (512, 512)


def _fit(img, size):
    """Cover `size`, cropping the overflow from the centre."""
    tw, th = size
    sw, sh = img.size
    scale = max(tw / sw, th / sh)
    nw, nh = max(tw, int(round(sw * scale))), max(th, int(round(sh * scale)))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - tw) // 2, (nh - th) // 2
    return img.crop((left, top, left + tw, top + th))


def _banner(img):
    """Banners are far wider than a video frame, so a plain centre crop throws
    away most of the image. Sit the fitted frame on a blurred fill instead."""
    tw, th = BANNER
    bg = _fit(img.copy(), BANNER).filter(ImageFilter.GaussianBlur(18))
    sw, sh = img.size
    scale = th / sh
    fw = max(1, int(round(sw * scale)))
    fg = img.resize((fw, th), Image.LANCZOS)
    if fw >= tw:
        return _fit(img, BANNER)
    bg.paste(fg, ((tw - fw) // 2, 0))
    return bg


def artwork(thumbnail, outdir):
    """Write banner.png, bg.png and jacket.png. Returns the filenames."""
    img = Image.open(thumbnail).convert("RGB")
    made = {}
    for name, fn in (("banner.png", _banner),
                     ("bg.png", lambda i: _fit(i, BACKGROUND)),
                     ("jacket.png", lambda i: _fit(i, JACKET))):
        fn(img.copy()).save(os.path.join(outdir, name), optimize=True)
        made[name.split(".")[0]] = name
    return made


import json, re
import paths

# Target integrated loudness. The pack sits between -3.9 and -9.4 LUFS, so
# this keeps most songs within a couple of dB of where they already are while
# lifting quiet outliers into line. TP of -1 dBTP also fixes true-peak
# clipping: several source masters measure above 0 dBTP as delivered.
TARGET_LUFS = -7.0
TARGET_TP = -1.0
# Ceiling the limiter aims at, below TARGET_TP on purpose: Vorbis does not
# decode back to the samples it was given, and near a ceiling that difference
# goes upward. Measured at +0.39 to +1.05 dB across this library, so a file
# limited to -1.0 ships at -0.6 or worse. -2.0 lands everything under -0.4.
LIMIT_TP = -2.0


def measure_loudness(src, pre_args=(), filters=()):
    """Pass one of a two-pass loudnorm, measured on the audio that ships.

    Measuring the trimmed and faded audio, not the raw source, matters: the
    trim removes silence and the fade changes the tail, both of which move
    the integrated figure.
    """
    chain = list(filters) + [
        f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:print_format=json"]
    out = subprocess.run(
        [paths.tool("ffmpeg"), "-nostdin", "-hide_banner", *pre_args, "-i", src,
         "-af", ",".join(chain), "-f", "null", "-"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL).stderr
    # loudnorm prints its JSON last, spanning several lines. Take the final
    # braced block rather than pattern-matching the contents.
    i, j = out.rfind("{"), out.rfind("}")
    if i == -1 or j <= i:
        return None
    try:
        return json.loads(out[i:j + 1])
    except json.JSONDecodeError:
        return None


def normalize_filter(stats):
    """Pass two: one gain for the whole song, then a true-peak limiter.

    loudnorm's linear=true looks like the transparent option and is the
    opposite. Its gain is capped so the output peak clears TP, so a song whose
    peak already exceeds the ceiling gets turned *down* however quiet it is --
    which is why the loudest-peaking songs in this library ended up 4 dB below
    the target while others sat on it. The loudness target has to win, and the
    peaks have to be dealt with separately.

    A limiter touches only the samples that would clip, where loudnorm's
    dynamic mode rides gain across the whole track. Measured across this
    library the loudness range moves by 0.0-0.9 dB on most songs; only the
    genuinely dynamic ones (a 14 dB crest factor against the usual 7) pay
    more, and those cannot be brought to library level any other way.
    """
    limiter = f"alimiter=limit={LIMIT_TP}dB:level=disabled"
    if not stats:
        return limiter
    gain = TARGET_LUFS - float(stats["input_i"])
    return f"volume={gain:.2f}dB,{limiter}"


def video(src, outdir, head, dur, height=720, fps=30, crf=28,
          name="bg.mp4", prog=None):
    """Trim and re-encode the music video to match the trimmed audio.

    Re-encoding rather than copying: source MVs run up to 4K60, which is far
    more than a background needs and stutters during gameplay.

    Settings are deliberately cheap. This plays behind a wall of scrolling
    arrows, so `medium`/crf 25 spends minutes of CPU and tens of megabytes on
    detail nobody will ever look at. The single quotes around min() are load
    bearing -- they stop ffmpeg reading the comma as a filter separator.
    """
    dest = os.path.join(outdir, name)
    # Through progress.run when a caller is watching: this is the longest
    # single call in a build by a wide margin, so a stop button that only
    # takes effect once it finishes is not a stop button.
    cmd = [
        paths.tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", src,
        "-ss", f"{head:.6f}", "-t", f"{dur:.6f}",
        "-an",
        "-vf", f"scale=-2:'min({height},ih)':flags=bicubic,fps={fps}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        dest]
    if prog is not None:
        import progress as _progress
        _progress.run(cmd, prog)
    else:
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    return name


# -- trimming an existing folder -------------------------------------------
#
# A --cut on a rechart used to move only the chart's last measure. The game
# does not stop there: #LASTSECONDHINT can lengthen a song but never shorten
# one (ReCalculateStepStatsAndLastSecond seeds the last second from it and
# then takes the max against the note data), so the audio and the video kept
# playing under a chart that had finished. The media has to be shortened.
#
# Everything here works from a master copy taken before the first cut, so a
# cut is reversible, repeatable, and never stacks one lossy encode on the
# last. Trimming the tail does not move beat 0: measured against this library
# it shifts by -1.4ms, the same as a stream copy, which is the noise floor of
# timing.resolve on a shorter file rather than a real shift. So none of this
# needs re-timing afterwards.

MASTERS = {"song.ogg": "song.master.ogg", "bg.mp4": "bg.master.mp4"}


def duration(path):
    """Length of a media file in seconds, or None. Reads the container
    header -- nothing is decoded."""
    try:
        out = subprocess.run(
            [paths.tool("ffprobe"), "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
            timeout=10).stdout.strip()
        return float(out)
    except Exception:
        return None


def master(outdir, name):
    """The untrimmed copy of `name`, made on first use. None if there is no
    such file in the folder."""
    src = os.path.join(outdir, name)
    if not os.path.exists(src):
        return None
    keep = os.path.join(outdir, MASTERS[name])
    if not os.path.exists(keep):
        shutil.copy2(src, keep)
    return keep


def full_length(outdir):
    """How long the song can be made, in song.ogg's own timeline: the master
    if a cut has been taken, the shipped file otherwise."""
    for name in (MASTERS["song.ogg"], "song.ogg"):
        d = duration(os.path.join(outdir, name))
        if d is not None:
            return d
    return None


def cut(outdir, at, fade=2.0, prog=None):
    """Shorten song.ogg and bg.mp4 so the song ends at `at` seconds.

    `at` is where the chart stops; the audio runs `fade` seconds further and
    tapers, which is what a cut sounds like rather than a cliff. An `at` past
    the end of the master restores both files instead -- that is how a cut is
    undone, and it is why the master is kept. Restoring a song that was never
    cut is free: no master is taken until there is something to trim.

    The video is stream-copied. It is re-encoded at build time to something a
    background can afford, and cutting seconds off the end is no reason to
    pay for that again or to lose another generation of quality.
    """
    full = full_length(outdir)
    if full is None:
        return None
    log = prog.note if prog is not None else (lambda *a: None)

    if at + fade >= full:
        restored = [n for n, keep in MASTERS.items()
                    if os.path.exists(os.path.join(outdir, keep))]
        for name in restored:
            shutil.copy2(os.path.join(outdir, MASTERS[name]),
                         os.path.join(outdir, name))
        if restored:
            log(f"  media restored to its full {full:.1f}s")
        return full

    dur = at + fade
    for name in MASTERS:
        src = master(outdir, name)
        if src is None:
            continue            # a song built with --novideo has no bg.mp4
        cmd = [paths.tool("ffmpeg"), "-nostdin", "-v", "error", "-y",
               "-i", src, "-t", f"{dur:.6f}"]
        cmd += (["-af", f"afade=t=out:st={at:.4f}:d={fade:.4f}",
                 "-c:a", "libvorbis", "-q:a", "6"] if name == "song.ogg"
                else ["-an", "-c", "copy"])
        cmd.append(os.path.join(outdir, name))
        if prog is not None:
            import progress as _progress
            _progress.run(cmd, prog)
        else:
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    log(f"  media cut to {dur:.1f}s ({at:.1f}s + {fade:.0f}s fade)")
    return at
