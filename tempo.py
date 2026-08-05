#!/usr/bin/env python3
"""Beat <-> time under a piecewise-constant tempo.

Everything upstream of this used a single BPM and a single beat 0, which is
right for a song recorded to a click and wrong for one that is not. A track
that drifts from 149.9 to 147.7 is only 1.5% out, but over a sixteen-second
section that accumulates to 0.24s -- more than two sixteenths -- and the
chart stops describing the music even though the tempo never "changed" in any
way a listener would name.

A song with one tempo is a map with one segment, and produces exactly the
numbers the old arithmetic did. That equivalence is the point: it means the
map can be adopted everywhere without special-casing the common song.
"""
import numpy as np


class Tempo:
    """A tempo map anchored at beat 0.

    `segments` is [(beat, bpm), ...] ascending, starting at beat 0 -- the same
    form #BPMS takes, so writing the header is a formatting job rather than a
    conversion. `beat0` is the time of beat 0, which is what #OFFSET encodes.
    """

    def __init__(self, beat0, segments):
        segs = sorted((float(b), float(v)) for b, v in segments)
        if not segs or segs[0][0] > 0:
            segs.insert(0, (0.0, segs[0][1] if segs else 120.0))
        if any(v <= 0 for _, v in segs):
            raise ValueError("tempo must be positive")
        self.beat0 = float(beat0)
        self.segments = segs
        self._beats = np.array([b for b, _ in segs])
        self._bpms = np.array([v for _, v in segs])
        # Seconds per beat, precomputed. The order matters: the code this
        # replaced multiplied a beat by a period, so doing the division first
        # here keeps a one-tempo song bit-identical. Computing (beat * 60)/bpm
        # instead differs in the last bit, which is enough to flip a threshold
        # test and quietly move notes.
        self._periods = 60.0 / self._bpms
        # Time at the start of each segment, accumulated left to right.
        t = [self.beat0]
        for i in range(1, len(segs)):
            t.append(t[-1] + (segs[i][0] - segs[i - 1][0]) * (60.0 / segs[i - 1][1]))
        self._times = np.array(t)

    # -- the two directions -------------------------------------------------

    def t_of_beat(self, beat):
        """Seconds at a beat position. Accepts scalars or arrays."""
        b = np.asarray(beat, dtype=float)
        i = np.clip(np.searchsorted(self._beats, b, side="right") - 1, 0, None)
        out = self._times[i] + (b - self._beats[i]) * self._periods[i]
        return float(out) if np.isscalar(beat) or out.ndim == 0 else out

    def beat_of_t(self, t):
        """Beat position at a time. The inverse of t_of_beat."""
        x = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self._times, x, side="right") - 1, 0, None)
        out = self._beats[i] + (x - self._times[i]) / self._periods[i]
        return float(out) if np.isscalar(t) or out.ndim == 0 else out

    # -- local tempo --------------------------------------------------------

    def bpm_at_beat(self, beat):
        b = np.asarray(beat, dtype=float)
        i = np.clip(np.searchsorted(self._beats, b, side="right") - 1, 0, None)
        out = self._bpms[i]
        return float(out) if np.isscalar(beat) or out.ndim == 0 else out

    def period_at_beat(self, beat):
        """Seconds per beat where `beat` falls."""
        b = np.asarray(beat, dtype=float)
        i = np.clip(np.searchsorted(self._beats, b, side="right") - 1, 0, None)
        out = self._periods[i]
        return float(out) if np.isscalar(beat) or out.ndim == 0 else out

    @property
    def bpm(self):
        """The opening tempo. For logging and for the meter model, which wants
        one number and is not sensitive to a couple of BPM either way."""
        return self.segments[0][1]

    @property
    def constant(self):
        return len(self.segments) == 1

    # -- serialisation ------------------------------------------------------

    def header(self):
        """The #BPMS value, e.g. '0.000=149.9000,88.000=147.7000'."""
        return ",".join(f"{b:.3f}={v:.4f}" for b, v in self.segments)

    @classmethod
    def parse_header(cls, beat0, raw):
        segs = []
        for part in str(raw).split(","):
            if "=" not in part:
                continue
            b, v = part.split("=")[:2]
            segs.append((float(b), float(v)))
        return cls(beat0, segs)

    @classmethod
    def from_times(cls, beat0, marks):
        """Build from (seconds, bpm) pairs on the song's own clock.

        The user hears tempo changes at times, not at beat numbers, but #BPMS
        is keyed by beat -- and the beat number of a change depends on every
        tempo before it. So walk forward, converting each mark with the map
        built so far.
        """
        marks = sorted((float(t), float(v)) for t, v in marks)
        if not marks:
            raise ValueError("no tempo marks")
        segs = [(0.0, marks[0][1])]
        tempo = cls(beat0, segs)
        for t, v in marks[1:]:
            beat = tempo.beat_of_t(t)
            if beat <= segs[-1][0]:
                continue                  # out of order or before beat 0
            segs = segs + [(beat, v)]
            tempo = cls(beat0, segs)
        return tempo

    def __repr__(self):
        return f"Tempo(beat0={self.beat0:.4f}, {self.header()})"
