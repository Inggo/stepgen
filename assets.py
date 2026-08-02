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


def video(src, outdir, head, dur, height=720, fps=30, crf=25, name="bg.mp4"):
    """Trim and re-encode the music video to match the trimmed audio.

    Re-encoding rather than copying: source MVs are often 1080p60, which is
    more than a background needs and can stutter during gameplay.
    """
    dest = os.path.join(outdir, name)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", src,
        "-ss", f"{head:.6f}", "-t", f"{dur:.6f}",
        "-an",
        "-vf", f"scale=-2:'min({height},ih)':flags=lanczos,fps={fps}",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        dest], check=True)
    return name
