#!/usr/bin/env python3
"""Errors a caller is expected to handle.

These exist because the library used to signal bad input with SystemExit,
which is right for a script and wrong for anything else: raised on a worker
thread it reads as a crash rather than as "that URL did not work", and a UI
has no way to tell the two apart. main() catches StepgenError and exits with
the same message, so the command line behaves exactly as it did.
"""


class StepgenError(Exception):
    """Something the user can fix: a bad time, an unreachable video, a tempo
    mark that does not parse."""


class MissingTool(StepgenError):
    """An external program is not installed or not where we were told."""


class Cancelled(StepgenError):
    """The caller asked for the operation to stop."""
