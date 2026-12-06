#!/usr/bin/env python
"""Counting, dwell time and speed statistics from a MOTChallenge-format tracking result.

Lines and zones are given in image pixels. Counting direction: ``in`` means crossing from the
right-hand to the left-hand side of the directed line ``x1,y1 -> x2,y2`` (image coordinates).

Example:
    python tools/analyze_tracks.py --tracks results/seq.txt --fps 25 --meters-per-pixel 0.02 \\
        --line 0,540,1920,540 --zone 300,300,900,300,900,800,300,800 --json stats.json --heatmap heat.png \\
        --width 1920 --height 1080
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from occtrack.analytics import heatmap, run_analytics, summarize_tracks  # noqa: E402
from occtrack.io import load_mot  # noqa: E402


def parse_numbers(text: str, n_min: int) -> list[float]:
    vals = [float(v) for v in text.split(",")]
    if len(vals) < n_min or len(vals) % 2:
        raise argparse.ArgumentTypeError(f"expected an even number (>= {n_min}) of comma-separated values")
    return vals


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", required=True, help="MOTChallenge txt file")
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--meters-per-pixel", type=float, default=1.0)
    p.add_argument("--line", action="append", default=[], help="x1,y1,x2,y2 (repeatable)")
    p.add_argument("--zone", action="append", default=[], help="x1,y1,x2,y2,x3,y3,... polygon (repeatable)")
    p.add_argument("--anchor", choices=["bottom", "center", "top"], default="bottom")
    p.add_argument("--min-conf", type=float, default=0.0)
    p.add_argument("--json", default=None)
    p.add_argument("--heatmap", default=None, help="write an occupancy heatmap PNG (needs --width/--height)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    args = p.parse_args()

    results = load_mot(args.tracks, min_conf=args.min_conf)
    lines = [(tuple(v[:2]), tuple(v[2:4])) for v in (parse_numbers(s, 4) for s in args.line)]
    zones = [list(zip(v[0::2], v[1::2], strict=True)) for v in (parse_numbers(s, 6) for s in args.zone)]
    counters, monitors = run_analytics(results, lines, zones, args.anchor)
    tracks = summarize_tracks(results, args.fps, args.meters_per_pixel)

    report = {
        "frames": len(results),
        "tracks": len(tracks),
        "lines": [{"line": [*c.a, *c.b], **c.counts} for c in counters],
        "zones": [
            {
                "polygon": [list(pt) for pt in m.polygon],
                "entries": m.entries,
                "exits": m.exits,
                "mean_dwell_s": float(np.mean(list(m.dwell_seconds(args.fps).values()) or [0.0])),
            }
            for m in monitors
        ],
        "mean_speed": float(np.mean([t["mean_speed"] for t in tracks] or [0.0])),
        "per_track": tracks,
    }
    for i, ln in enumerate(report["lines"]):
        print(f"line {i}: in={ln['in']} out={ln['out']}")
    for i, z in enumerate(report["zones"]):
        print(f"zone {i}: entries={z['entries']} exits={z['exits']} mean dwell={z['mean_dwell_s']:.1f}s")
    print(f"{report['tracks']} tracks, mean speed {report['mean_speed']:.3f} units/s")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
    if args.heatmap:
        if not (args.width and args.height):
            raise SystemExit("--heatmap needs --width and --height")
        from PIL import Image

        h = heatmap(results, (args.height, args.width), bins=(64, max(int(64 * args.height / args.width), 1)))
        img = (255 * np.sqrt(h / max(h.max(), 1))).astype(np.uint8)
        Image.fromarray(img).resize((args.width, args.height), Image.BILINEAR).save(args.heatmap)


if __name__ == "__main__":
    main()
