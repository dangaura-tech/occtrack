import numpy as np
import pytest

from occtrack.analytics import (
    heatmap,
    point_in_polygon,
    run_analytics,
    signed_side,
    speeds,
    summarize_tracks,
    trajectories,
)


def _rows(tid, x, y, w=20, h=40):
    """MOT-style row with the feet at (x, y)."""
    return np.array([[tid, x - w / 2, y - h, x + w / 2, y, 1.0, 1.0]])


def _walk(tid, start, end, frames, f0=1):
    return {f0 + i: _rows(tid, *(np.array(start) + (np.array(end) - start) * i / (frames - 1))) for i in range(frames)}


def merge(*walks):
    out = {}
    for w in walks:
        for f, r in w.items():
            out[f] = np.vstack([out[f], r]) if f in out else r
    return out


def test_point_in_polygon_and_side():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    pts = np.array([[5, 5], [11, 5], [-1, 5], [5, 11], [9.9, 0.1]])
    assert point_in_polygon(pts, sq).tolist() == [True, False, False, False, True]
    tri = [(0, 0), (10, 0), (0, 10)]
    assert point_in_polygon(np.array([[2, 2], [8, 8]]), tri).tolist() == [True, False]
    assert signed_side(np.array([[0, 5]]), (0, 0), (10, 0))[0] > 0  # below an x-axis line in image coords


def test_line_counter_counts_directed_crossings_once():
    line = ((50, 0), (50, 200))  # vertical line at x = 50
    results = merge(
        _walk(1, (10, 100), (90, 100), 30), _walk(2, (90, 60), (10, 60), 30), _walk(3, (10, 150), (40, 150), 30)
    )
    counters, _ = run_analytics(results, lines=[line])
    c = counters[0].counts
    assert c["in"] + c["out"] == 2 and c["in"] == 1 and c["out"] == 1  # track 3 never reaches the line
    assert set(counters[0].crossed) == {1, 2}
    assert counters[0].crossed[1] != counters[0].crossed[2]


def test_jitter_on_the_line_is_not_counted_and_extension_does_not_count():
    line = ((50, 0), (50, 100))
    rng = np.random.default_rng(0)
    jitter = {i + 1: _rows(1, 50 + rng.uniform(-1.5, 1.5), 50) for i in range(60)}
    counters, _ = run_analytics(jitter, lines=[line])
    assert sum(counters[0].counts.values()) == 0
    # crosses the infinite extension of the line below the segment (y = 150 > 100): not a crossing
    beyond = _walk(2, (10, 150), (90, 150), 20)
    counters, _ = run_analytics(beyond, lines=[line])
    assert sum(counters[0].counts.values()) == 0
    # a single track crossing back and forth is counted each time
    there_back = {**_walk(3, (10, 50), (90, 50), 20), **_walk(3, (90, 50), (10, 50), 20, f0=21)}
    counters, _ = run_analytics(there_back, lines=[line])
    assert counters[0].counts["in"] + counters[0].counts["out"] == 2


def test_zone_monitor_entries_exits_dwell_and_occupancy():
    zone = [(40, 40), (80, 40), (80, 80), (40, 80)]
    results = merge(_walk(1, (10, 60), (110, 60), 50), {f: _rows(2, 60, 60) for f in range(1, 51)})
    _, (mon,) = run_analytics(results, zones=[zone])
    assert mon.entries == 2 and mon.exits == 1  # track 1 passes through, track 2 stays
    assert mon.dwell[2] == 50 and 15 < mon.dwell[1] < 30
    assert mon.occupancy == 1
    assert mon.dwell_seconds(25)[2] == pytest.approx(2.0)


def test_trajectories_speeds_and_summary():
    results = _walk(7, (0, 100), (100, 100), 51)  # 2 px / frame
    tr = trajectories(results)[7]
    assert tr.shape == (51, 3) and tr[0, 1] == 0 and tr[-1, 1] == 100
    sp = speeds(tr, fps=25, meters_per_pixel=0.01)
    np.testing.assert_allclose(sp[5:-5], 0.5, atol=1e-6)  # 2 px * 0.01 m * 25 fps
    # a homography that doubles x doubles the speed
    H = np.diag([2.0, 1.0, 1.0])
    np.testing.assert_allclose(speeds(tr, 25, homography=H)[10], 100.0, atol=1e-6)
    (s,) = summarize_tracks(results, fps=25, meters_per_pixel=0.01)
    assert s["frames"] == 51 and s["path_length"] == pytest.approx(1.0)
    assert s["max_speed"] == pytest.approx(0.5, abs=1e-6)
    assert speeds(tr[:1], 25).tolist() == [0.0]


def test_heatmap_accumulates_positions():
    results = {f: _rows(1, 100, 80) for f in range(10)}
    h = heatmap(results, shape=(120, 160), bins=(16, 12))
    assert h.shape == (12, 16) and h.sum() == 10 and h[8, 10] == 10
