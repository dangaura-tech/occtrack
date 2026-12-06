"""Trajectory analytics on top of tracker output: counting, dwell time and speed.

Everything works on plain ``{frame: array[K, 7]}`` results (see :func:`occtrack.io.load_mot`)
or on live ``Track`` boxes, with the reference point of a box chosen explicitly. For people the
bottom-centre ("feet") is the right point: it lies on the ground plane, so it is not shifted
by body height and matches how counting lines and zones are drawn on a floor plan.

* :class:`LineCounter` counts directed crossings of a segment. A crossing is detected from
  the sign change of the point's side relative to the line **and** a hit of the segment
  itself, with a small hysteresis band so jitter around the line is not counted twice.
* :class:`ZoneMonitor` tracks entries, exits and dwell time inside a polygon.
* :func:`speeds` converts per-frame displacement to real units using a metres-per-pixel
  scale (or a ground-plane homography) and smooths it with a short window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def anchor_point(xyxy: np.ndarray, anchor: str = "bottom") -> np.ndarray:
    """Reference point(s) of box(es): ``bottom`` (feet), ``center`` or ``top``."""
    b = np.atleast_2d(np.asarray(xyxy, float))
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = {"bottom": b[:, 3], "center": (b[:, 1] + b[:, 3]) / 2, "top": b[:, 1]}[anchor]
    return np.stack([cx, cy], 1)


def signed_side(p: np.ndarray, a: Point, b: Point) -> np.ndarray:
    """Positive on the left of the directed line a -> b (image coordinates, y down)."""
    p = np.atleast_2d(np.asarray(p, float))
    return (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])


def point_in_polygon(points: np.ndarray, polygon: Sequence[Point]) -> np.ndarray:
    """Even-odd rule, vectorised over points."""
    pts = np.atleast_2d(np.asarray(points, float))
    poly = np.asarray(polygon, float)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = *poly[i], *poly[j]
        cond = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= cond & (x < x_cross)
        j = i
    return inside


@dataclass
class LineCounter:
    """Counts crossings of the segment ``a -> b``. ``in`` = from the right to the left side.

    ``margin`` (pixels) is a dead band around the line: a track only changes side after
    leaving the band, so jitter on the line cannot produce spurious counts.
    """

    a: Point
    b: Point
    margin: float = 3.0
    counts: Dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    _side: Dict[int, int] = field(default_factory=dict, repr=False)
    _last: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    crossed: Dict[int, str] = field(default_factory=dict, repr=False)

    def _hits_segment(self, p0: np.ndarray, p1: np.ndarray) -> bool:
        """The track's step crosses the line *within the segment* (not just its extension)."""
        d = np.array(self.b) - np.array(self.a)
        denom = d[0] * (p1[1] - p0[1]) - d[1] * (p1[0] - p0[0])
        if abs(denom) < 1e-12:
            return False
        r = p0 - np.array(self.a)
        t = ((p1[0] - p0[0]) * r[1] - (p1[1] - p0[1]) * r[0]) / -denom
        return -1e-9 <= t <= 1 + 1e-9

    def update(self, track_id: int, point: np.ndarray) -> Optional[str]:
        """Feed one track position; returns ``'in'``, ``'out'`` or ``None``."""
        p = np.asarray(point, float)
        length = float(np.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])) or 1.0
        s = float(signed_side(p, self.a, self.b)[0]) / length  # signed distance in pixels
        side = 0 if abs(s) < self.margin else (1 if s > 0 else -1)
        event = None
        prev_side = self._side.get(track_id, 0)
        if side != 0:
            if prev_side != 0 and side != prev_side and self._hits_segment(self._last[track_id], p):
                event = "in" if side > 0 else "out"
                self.counts[event] += 1
                self.crossed[track_id] = event
            self._side[track_id] = side
            self._last[track_id] = p
        elif track_id not in self._last:
            self._last[track_id] = p
        return event

    def update_frame(self, rows: np.ndarray, anchor: str = "bottom") -> List[Tuple[int, str]]:
        """Feed one frame of ``[id, x1, y1, x2, y2, ...]`` rows; returns the crossings it caused."""
        pts = anchor_point(rows[:, 1:5], anchor)
        out = []
        for tid, p in zip(rows[:, 0].astype(int), pts, strict=True):
            e = self.update(int(tid), p)
            if e:
                out.append((int(tid), e))
        return out


@dataclass
class ZoneMonitor:
    """Entries, exits and dwell time (frames) of tracks inside a polygon."""

    polygon: Sequence[Point]
    min_dwell: int = 1
    entries: int = 0
    exits: int = 0
    dwell: Dict[int, int] = field(default_factory=dict)
    _inside: Dict[int, bool] = field(default_factory=dict, repr=False)

    def update_frame(self, rows: np.ndarray, anchor: str = "bottom") -> None:
        if not len(rows):
            return
        inside = point_in_polygon(anchor_point(rows[:, 1:5], anchor), self.polygon)
        for tid, now in zip(rows[:, 0].astype(int), inside, strict=True):
            tid = int(tid)
            was = self._inside.get(tid, False)
            if now and not was:
                self.entries += 1
            elif was and not now:
                self.exits += 1
            self._inside[tid] = bool(now)
            if now:
                self.dwell[tid] = self.dwell.get(tid, 0) + 1

    def dwell_seconds(self, fps: float) -> Dict[int, float]:
        return {t: n / fps for t, n in self.dwell.items() if n >= self.min_dwell}

    @property
    def occupancy(self) -> int:
        return sum(self._inside.values())


def trajectories(results: Dict[int, np.ndarray], anchor: str = "bottom") -> Dict[int, np.ndarray]:
    """``{track id: array[T, 3]}`` of ``frame, x, y`` sorted by frame."""
    out: Dict[int, List[List[float]]] = {}
    for f in sorted(results):
        rows = results[f]
        for tid, p in zip(rows[:, 0].astype(int), anchor_point(rows[:, 1:5], anchor), strict=True):
            out.setdefault(int(tid), []).append([f, *p])
    return {t: np.array(v) for t, v in out.items()}


def speeds(
    traj: np.ndarray,
    fps: float,
    meters_per_pixel: float = 1.0,
    window: int = 5,
    homography: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Speed (units/s) at every sample of a ``frame, x, y`` trajectory.

    With a 3x3 ``homography`` the points are first mapped to ground-plane coordinates (metres),
    which removes perspective foreshortening; otherwise a uniform ``meters_per_pixel`` is used.
    Speed is the displacement over a centred window of ``window`` samples divided by its
    duration, which averages out detection jitter.
    """
    t = np.asarray(traj, float)
    if len(t) < 2:
        return np.zeros(len(t))
    xy = t[:, 1:3]
    if homography is not None:
        h = np.c_[xy, np.ones(len(xy))] @ np.asarray(homography, float).T
        xy = h[:, :2] / h[:, 2:3]
    else:
        xy = xy * meters_per_pixel
    n, half = len(t), max(window // 2, 1)
    out = np.zeros(n)
    for i in range(n):
        lo, hi = max(i - half, 0), min(i + half, n - 1)
        dt = (t[hi, 0] - t[lo, 0]) / fps
        out[i] = np.linalg.norm(xy[hi] - xy[lo]) / dt if dt > 0 else 0.0
    return out


def summarize_tracks(results: Dict[int, np.ndarray], fps: float, meters_per_pixel: float = 1.0) -> List[Dict]:
    """Per-track length, duration, path length and mean / max speed."""
    rows = []
    for tid, tr in sorted(trajectories(results).items()):
        sp = speeds(tr, fps, meters_per_pixel)
        path = float(np.linalg.norm(np.diff(tr[:, 1:3], axis=0), axis=1).sum() * meters_per_pixel)
        rows.append({
            "id": tid, "first_frame": int(tr[0, 0]), "last_frame": int(tr[-1, 0]), "frames": len(tr),
            "duration_s": (tr[-1, 0] - tr[0, 0] + 1) / fps, "path_length": path,
            "mean_speed": float(sp.mean()), "max_speed": float(sp.max()),
        })  # fmt: skip
    return rows


def heatmap(results: Dict[int, np.ndarray], shape: Tuple[int, int], bins: Tuple[int, int] = (48, 27),
            anchor: str = "bottom") -> np.ndarray:  # fmt: skip
    """Occupancy histogram ``(rows, cols)`` of reference points over the image of ``shape = (H, W)``."""
    pts = np.concatenate([anchor_point(r[:, 1:5], anchor) for r in results.values() if len(r)] or [np.zeros((0, 2))])
    h, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(bins[1], bins[0]), range=[[0, shape[0]], [0, shape[1]]])
    return h


def run_analytics(
    results: Dict[int, np.ndarray],
    lines: Iterable[Tuple[Point, Point]] = (),
    zones: Iterable[Sequence[Point]] = (),
    anchor: str = "bottom",
) -> Tuple[List[LineCounter], List[ZoneMonitor]]:
    counters = [LineCounter(a, b) for a, b in lines]
    monitors = [ZoneMonitor(z) for z in zones]
    for f in sorted(results):
        for c in counters:
            c.update_frame(results[f], anchor)
        for m in monitors:
            m.update_frame(results[f], anchor)
    return counters, monitors
