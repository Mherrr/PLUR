import numpy as np

from backend.sim.festival import run_festival
from backend.venue.loader import load_venue_from_geojson


def _small_venue():
    lon0, lat0, d = -118.34, 33.95, 0.0012                 # ~110 m square
    ring = [[lon0, lat0], [lon0 + d, lat0], [lon0 + d, lat0 + d], [lon0, lat0 + d], [lon0, lat0]]
    pt = lambda fx, fy: [lon0 + fx * d, lat0 + fy * d]
    feats = [
        {"type": "Feature", "properties": {"type": "walkable"}, "geometry": {"type": "Polygon", "coordinates": [ring]}},
        {"type": "Feature", "properties": {"type": "stage", "id": "a", "name": "A"}, "geometry": {"type": "Point", "coordinates": pt(0.2, 0.8)}},
        {"type": "Feature", "properties": {"type": "stage", "id": "b", "name": "B"}, "geometry": {"type": "Point", "coordinates": pt(0.8, 0.8)}},
        {"type": "Feature", "properties": {"type": "gate", "id": "g", "name": "Gate"}, "geometry": {"type": "Point", "coordinates": pt(0.5, 0.1)}},
        {"type": "Feature", "properties": {"type": "facility", "id": "w", "facility_type": "water"}, "geometry": {"type": "Point", "coordinates": pt(0.5, 0.5)}},
    ]
    return load_venue_from_geojson({"type": "FeatureCollection", "features": feats}, {"grid_cell_m": 2.0})


SETLIST = [
    {"artist": "Opener", "stage": "a", "start": "15:00", "end": "15:30"},
    {"artist": "Other", "stage": "b", "start": "15:00", "end": "15:30"},
    {"artist": "Closer", "stage": "b", "start": "15:30", "end": "16:00"},
]


def test_full_day_runs_and_everyone_arrives():
    v = _small_venue()
    res = run_festival(v, SETLIST, {"Opener": 0.3, "Other": 0.5, "Closer": 0.9},
                       tickets_sold=2000, n_agents=150)
    frames = res["frames"]
    # The logistic arrival curve tops out at 0.9945 (not 1.0) at music end, so
    # about 0.5% of agents never spawn; see the known gaps in the README.
    assert frames and frames[-1]["n_arrived"] >= 0.99 * 150
    assert max(f["n_active"] for f in frames) > 100
    assert frames[-1]["n_exited"] > 0                       # egress began after music end
    lo_lon, lo_lat, hi_lon, hi_lat = v.bbox_lonlat
    for f in frames[::10]:
        for lon, lat, _, _ in f["agents"]:
            assert lo_lon - 1e-4 <= lon <= hi_lon + 1e-4 and lo_lat - 1e-4 <= lat <= hi_lat + 1e-4


def test_simulation_is_deterministic():
    v = _small_venue()
    draw = {"Opener": 0.3, "Other": 0.5, "Closer": 0.9}
    a = run_festival(v, SETLIST, draw, tickets_sold=2000, n_agents=60)
    b = run_festival(v, SETLIST, draw, tickets_sold=2000, n_agents=60)
    assert a["frames"][-1] == b["frames"][-1]


def test_barriers_are_rasterized_out():
    v = _small_venue()
    lon0, lat0, d = -118.34, 33.95, 0.0012
    wall = [[lon0 + 0.45 * d, lat0], [lon0 + 0.55 * d, lat0], [lon0 + 0.55 * d, lat0 + d],
            [lon0 + 0.45 * d, lat0 + d], [lon0 + 0.45 * d, lat0]]       # splits the venue in two
    res = run_festival(v, SETLIST, {"Opener": 0.3, "Other": 0.5, "Closer": 0.9},
                       tickets_sold=2000, n_agents=60, extra_obstacles=[wall])
    for f in res["frames"]:
        for lon, *_ in f["agents"]:
            assert not (lon0 + 0.47 * d < lon < lon0 + 0.53 * d)
