#!/usr/bin/env python3
"""Banner, background, jacket and background video for a song folder.

The video is trimmed with exactly the same head/length as the audio -- if it
is not, the background drifts out of sync with the song.
"""
import os, subprocess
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

# Target integrated loudness. The pack sits between -3.9 and -9.4 LUFS, so
# this keeps most songs within a couple of dB of where they already are while
# lifting quiet outliers into line. TP of -1 dBTP also fixes true-peak
# clipping: several source masters measure above 0 dBTP as delivered.
TARGET_LUFS = -7.0
TARGET_TP = -1.0


def measure_loudness(src, pre_args=(), filters=()):
    """Pass one of a two-pass loudnorm, measured on the audio that ships.

    Measuring the trimmed and faded audio, not the raw source, matters: the
    trim removes silence and the fade changes the tail, both of which move
    the integrated figure.
    """
    chain = list(filters) + [
        f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:print_format=json"]
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", *pre_args, "-i", src,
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


def loudnorm_filter(stats):
    """Pass two: apply the measured correction.

    linear=true means a single gain rather than dynamic compression, so the
    music's own dynamics survive untouched. ffmpeg falls back to dynamic mode
    on its own if the gain needed would breach the true-peak ceiling.
    """
    if not stats:
        return f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}"
    return (f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA=11"
            f":measured_I={stats['input_i']}"
            f":measured_TP={stats['input_tp']}"
            f":measured_LRA={stats['input_lra']}"
            f":measured_thresh={stats['input_thresh']}"
            f":offset={stats.get('target_offset', 0)}"
            f":linear=true:print_format=summary")


def video(src, outdir, head, dur, height=720, fps=30, crf=28, name="bg.mp4"):
    """Trim and re-encode the music video to match the trimmed audio.

    Re-encoding rather than copying: source MVs run up to 4K60, which is far
    more than a background needs and stutters during gameplay.

    Settings are deliberately cheap. This plays behind a wall of scrolling
    arrows, so `medium`/crf 25 spends minutes of CPU and tens of megabytes on
    detail nobody will ever look at. The single quotes around min() are load
    bearing -- they stop ffmpeg reading the comma as a filter separator.
    """
    dest = os.path.join(outdir, name)
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src,
        "-ss", f"{head:.6f}", "-t", f"{dur:.6f}",
        "-an",
        "-vf", f"scale=-2:'min({height},ih)':flags=bicubic,fps={fps}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        dest], check=True, stdin=subprocess.DEVNULL)
    return name
