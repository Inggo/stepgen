#!/usr/bin/env python3
"""Stage-level progress reporting and cancellation.

The library had one switch, `quiet`, so a caller could have every line printed
to a terminal or nothing at all. Neither is much use to a UI: a build runs for
minutes, most of it inside a single ffmpeg call, and a window with no
indication of what it is doing looks hung.

Progress carries the log messages as well as the stage fractions, so the
terminal output stays exactly what it was -- `log` becomes `progress.note` and
prints the same strings in the same order -- while a UI gets the same
information as structured events.

Weights are relative and rough on purpose. They only decide how the bar moves,
and being wrong about them costs nothing but an uneven bar; measuring them
properly would mean timing an encode before running it.
"""
import os
import subprocess
import time
from errors import Cancelled, StepgenError


class Progress:
    """Reports what a long operation is doing, and asks whether to stop.

    `stages` is [(name, weight), ...] declared up front, so a fraction exists
    from the first event rather than only once the work is nearly done.
    """

    def __init__(self, stages=(), on_event=None, quiet=False,
                 should_cancel=None):
        self.stages = list(stages)
        self.on_event = on_event
        self.quiet = quiet
        self.should_cancel = should_cancel
        self.total = sum(w for _, w in self.stages) or 1.0
        self.done = 0.0
        self.current = None
        self.started = time.monotonic()

    # -- the caller's side -------------------------------------------------

    def begin(self, name, detail=""):
        """Move to a named stage. Unknown names are allowed and weigh 1."""
        self.check()
        if self.current is not None:
            self.done += self._weight(self.current)
        self.current = name
        self._emit(detail=detail)

    def step(self, done, total, detail=""):
        """Progress inside the current stage, e.g. 3 of 5 difficulties."""
        self.check()
        if total > 0:
            frac = max(0.0, min(1.0, done / total))
            self._emit(within=frac, detail=detail)

    def finish(self, detail="done"):
        """Close the last stage. Without this the bar stops short of the end,
        because nothing follows the final begin() to account for its weight."""
        if self.current is not None:
            self.done += self._weight(self.current)
            self.current = None
        self.done = self.total
        self._emit(detail=detail)

    def note(self, *args):
        """A line of log output. Signature matches print() so it can replace
        the `log` callable the build functions already use."""
        text = " ".join(str(a) for a in args)
        if not self.quiet and self.on_event is None:
            print(text)
        if self.on_event is not None:
            self.on_event({"type": "log", "stage": self.current,
                           "fraction": self.fraction(), "message": text})

    def check(self):
        """Raise Cancelled if the caller has asked to stop.

        Called at every stage boundary, which is the only place stopping is
        safe -- a half-written .ssc or a half-encoded video is worse than
        finishing.
        """
        if self.should_cancel is not None and self.should_cancel():
            raise Cancelled("cancelled")

    def fraction(self, within=0.0):
        return min(1.0, (self.done + self._weight(self.current) * within)
                   / self.total)

    @property
    def elapsed(self):
        return time.monotonic() - self.started

    # -- internals ---------------------------------------------------------

    def _weight(self, name):
        for n, w in self.stages:
            if n == name:
                return float(w)
        return 1.0

    def _emit(self, within=0.0, detail=""):
        if self.on_event is None:
            return
        self.on_event({"type": "progress", "stage": self.current,
                       "fraction": self.fraction(within), "detail": detail,
                       "elapsed": self.elapsed})


def run(cmd, prog, poll=0.25, **kw):
    """subprocess.run, but able to notice a cancellation while it waits.

    The encodes are the only calls long enough for cancelling to matter, and
    blocking in wait() means a UI's stop button does nothing until ffmpeg
    finishes on its own -- which for a video re-encode can be minutes.
    """
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, **kw)
    try:
        while True:
            try:
                rc = p.wait(timeout=poll)
                break
            except subprocess.TimeoutExpired:
                prog.check()
    except BaseException:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
        raise
    if rc != 0:
        raise StepgenError(f"{os.path.basename(cmd[0])} failed with code {rc}")
    return rc



def resolve(progress, quiet, stages):
    """The progress object a build function should use.

    Keeps `quiet=` working for every existing caller: passing neither gives
    the printing behaviour the command line has always had.
    """
    if progress is not None:
        if not progress.stages:
            progress.stages = list(stages)
            progress.total = sum(w for _, w in stages) or 1.0
        return progress
    return Progress(stages=stages, quiet=quiet)


# Rough relative costs of a full build. The video re-encode dominates
# everything else put together, which is why a bar that ignores it is
# useless.
BUILD_STAGES = (("timing", 2), ("audio", 4), ("artwork", 1), ("video", 14),
                ("charting", 8), ("writing", 1), ("checking", 2))
# No download, no transcode, no artwork, no video.
RECHART_STAGES = (("timing", 2), ("charting", 8), ("writing", 1),
                  ("checking", 2))
