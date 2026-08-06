#!/usr/bin/env python3
"""Where ITGMania lives, and where the external tools are.

Every module used to carry its own copy of an absolute path to one person's
songs folder, which is fine for a script run by its author and stops being
fine the moment it runs anywhere else -- another machine, another OS, or a UI
that has to ask the user where their game is installed.

Resolution is the same shape everywhere: an environment variable wins, then a
config file, then auto-detection, and anything already passed in as an
argument beats all three. Auto-detection is what makes the common case need no
configuration at all.
"""
import json
import os
import shutil
from errors import MissingTool

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "stepgen.json")

# Programs that get shelled out to, and what to say when one is not there.
TOOLS = {
    "ffmpeg": "ffmpeg (apt install ffmpeg, or ffmpeg.org/download.html)",
    "ffprobe": "ffprobe, which ships with ffmpeg",
    "ffplay": "ffplay, which ships with ffmpeg",
    "yt-dlp": "yt-dlp (pip install yt-dlp, or github.com/yt-dlp/yt-dlp)",
}

_config = None


def config():
    """Contents of stepgen.json, or {} if there is none. Read once."""
    global _config
    if _config is None:
        try:
            with open(CONFIG, encoding="utf-8") as fh:
                _config = json.load(fh)
        except (OSError, ValueError):
            _config = {}
    return _config


def _setting(env, key):
    """Environment variable, then config file, then nothing."""
    return os.environ.get(env) or config().get(key)


def itg_root():
    """The ITGMania folder: the one with Songs/ in it.

    A portable install keeps Songs/ and Cache/ side by side under one folder,
    which is the layout worth optimising for -- it needs no per-OS notion of
    where user data lives, and it is the same on Windows and Linux.

    Auto-detection looks for that folder rather than for the game binary,
    because Songs/ is the only part this program touches. The parent of this
    repository is checked first and is deliberately the common case: keeping
    the generator inside the ITGMania folder means nothing needs configuring.
    """
    got = _setting("STEPGEN_ITG_ROOT", "itg_root")
    if got:
        return os.path.abspath(os.path.expanduser(got))
    for cand in (os.path.dirname(HERE),
                 os.path.expanduser("~/itgmania"),
                 os.path.expanduser("~/.itgmania"),
                 os.getcwd()):
        if os.path.isdir(os.path.join(cand, "Songs")):
            return os.path.abspath(cand)
    # Nothing found. Return the most likely spot rather than raising, so that
    # an explicit --songs-root still works without a root existing at all.
    return os.path.dirname(HERE)


def songs_root():
    """Where song folders live."""
    got = _setting("STEPGEN_SONGS", "songs")
    if got:
        return os.path.abspath(os.path.expanduser(got))
    return os.path.join(itg_root(), "Songs")


def cache_dir():
    """Where ITGMania caches parsed songs.

    A portable install puts this under the root. A Linux install from a
    package does not: it keeps songs wherever the user unpacked them and its
    cache under ~/.itgmania, and that split layout has to keep working or
    every existing song would stop having its cache dropped on a rebuild --
    which looks exactly like the rebuild having done nothing.
    """
    got = _setting("STEPGEN_CACHE", "cache")
    if got:
        return os.path.abspath(os.path.expanduser(got))
    under_root = os.path.join(itg_root(), "Cache", "Songs")
    if os.path.isdir(os.path.dirname(under_root)):
        return under_root
    legacy = os.path.expanduser("~/.itgmania/Cache/Songs")
    if os.path.isdir(legacy):
        return legacy
    return under_root


def tool(name):
    """Absolute path to an external program, or raise MissingTool.

    shutil.which is what makes this work on Windows: it consults PATHEXT, so
    "ffmpeg" finds ffmpeg.exe without the caller knowing which platform it is
    on. Neither ffmpeg nor yt-dlp is on PATH by default there, hence the
    override and the bin/ directory beside the game.
    """
    env = "STEPGEN_" + name.upper().replace("-", "_")
    got = _setting(env, name)
    if got:
        got = os.path.expanduser(got)
        found = shutil.which(got) or (got if os.path.isfile(got) else None)
        if not found:
            raise MissingTool(f"{name} was set to {got!r}, which is not there. "
                              f"Unset {env} to search PATH instead.")
        return found
    found = shutil.which(name) or shutil.which(name, path=os.path.join(itg_root(), "bin"))
    if not found:
        raise MissingTool(
            f"cannot find {name}. Install {TOOLS.get(name, name)}, or set "
            f"{env} to its full path.")
    return found


def describe():
    """One line per resolved location, for --where and for a UI's setup page."""
    out = [("ITGMania root", itg_root()),
           ("songs", songs_root()),
           ("cache", cache_dir())]
    for name in TOOLS:
        try:
            out.append((name, tool(name)))
        except MissingTool as e:
            out.append((name, f"NOT FOUND -- {e}"))
    return out


if __name__ == "__main__":
    for label, value in describe():
        print(f"  {label:15s} {value}")
