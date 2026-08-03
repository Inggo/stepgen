#!/usr/bin/env python3
"""Report the note-colour mix of each chart in a song folder.

Shows how much of a chart is 4ths, 8ths, 16ths and so on -- the thing that
decides whether a difficulty can contain bursts at all.
"""
import re
import sys
from collections import Counter
from fractions import Fraction


def main(path):
    txt = open(path, encoding="utf-8").read().replace("\r", "")
    print(f"\n=== {path.split('/')[-2]}")
    for block in txt.split("#NOTEDATA:;")[1:]:
        diff = re.search(r"#DIFFICULTY:(\w+);", block)
        meter = re.search(r"#METER:(\d+);", block)
        if not diff or "#NOTES:" not in block:
            continue
        body = block.split("#NOTES:", 1)[1].split(";", 1)[0]
        q = Counter()
        for measure in body.split(","):
            lines = [l.strip() for l in measure.strip().split("\n") if l.strip()]
            n = len(lines)
            for li, line in enumerate(lines):
                if len(line) >= 4 and any(c in "12" for c in line):
                    q[Fraction(li, n).denominator] += 1
        total = sum(q.values())
        if not total:
            continue
        mix = "  ".join(f"1/{k}:{100 * v / total:4.1f}%"
                        for k, v in sorted(q.items()))
        print(f"  {diff.group(1):<10} meter {meter.group(1):>2}   {mix}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
