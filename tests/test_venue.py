import numpy as np

from backend.venue.loader import load_venue_from_geojson


def test_bundled_venue_grid(venue):
    assert venue.grid_shape == (656, 559)
    assert venue.cell_m == 1.5
    assert int(venue.occupancy.sum()) == 109_445
    assert len(venue.stages) == 5 and len(venue.gates) == 1 and len(venue.facilities) == 11


def test_bars_are_amenities_not_obstacles(venue):
    types = sorted(f["facility_type"] for f in venue.facilities)
    assert types.count("bar") == 5
    for bar in (f for f in venue.facilities if f["facility_type"] == "bar"):
        ox, oy = venue.origin_m
        r = int((bar["pos_m"][1] - oy) / venue.cell_m)
        c = int((bar["pos_m"][0] - ox) / venue.cell_m)
        window = venue.occupancy[r - 3:r + 4, c - 3:c + 4]
        assert window.any()                     # agents can reach the bar


def test_lonlat_round_trip(venue):
    s = venue.stages[0]
    lon, lat = venue.to_lonlat(*s["pos_m"])
    assert np.allclose([lon, lat], s["lonlat"], atol=1e-7)


def test_obstacles_are_subtracted():
    square = [[-118.34, 33.95], [-118.338, 33.95], [-118.338, 33.952], [-118.34, 33.952], [-118.34, 33.95]]
    hole = [[-118.3392, 33.9508], [-118.3388, 33.9508], [-118.3388, 33.9512], [-118.3392, 33.9512], [-118.3392, 33.9508]]
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"type": "walkable"}, "geometry": {"type": "Polygon", "coordinates": [square]}},
        {"type": "Feature", "properties": {"type": "obstacle", "subtype": "structure"}, "geometry": {"type": "Polygon", "coordinates": [hole]}},
    ]}
    v = load_venue_from_geojson(gj, {"grid_cell_m": 2.0})
    x, y = v.to_utm(-118.339, 33.951)              # centre of the obstacle
    r = int((y - v.origin_m[1]) / v.cell_m)
    c = int((x - v.origin_m[0]) / v.cell_m)
    assert not v.occupancy[r, c]
    assert v.occupancy.sum() > 0
