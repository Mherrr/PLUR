import numpy as np

from backend.sim.micro import (
    _build_spatial_hash, _force_kernel, _precompute_walls,
    A_REP, B_REP, A_WALL, B_WALL, HASH_CELL, K_BODY, KAPPA, MASS, RADIUS, TAU,
)
from backend.sim.pathfinding import (
    compute_flow_field, compute_wall_cost_field, precompute_distance_field, sample_flow,
)


def _forces(venue, pos, vel, dest, v0, cell, rows, cols):
    occ = venue.occupancy.astype(bool)
    wd, gx, gy = _precompute_walls(occ, venue.cell_m)
    ox, oy = venue.origin_m
    gr, gc = venue.grid_shape
    order, offsets = _build_spatial_hash(pos, cell, ox, oy, rows, cols)
    return _force_kernel(pos, vel, dest, v0, wd, gx, gy, float(ox), float(oy), float(venue.cell_m),
                         gr, gc, order, offsets, float(ox), float(oy), float(cell), rows, cols,
                         MASS, TAU, A_REP, B_REP, A_WALL, B_WALL, K_BODY, KAPPA, RADIUS)


def test_spatial_hash_matches_all_pairs(venue):
    # One giant hash cell puts every agent in every stencil: an exact all-pairs sum.
    rng = np.random.default_rng(0)
    stage = np.array(venue.stages[0]["pos_m"])
    n = 400
    ang, rad = rng.uniform(0, 2 * np.pi, n), rng.uniform(2, 30, n)
    pos = stage + np.column_stack([np.cos(ang), np.sin(ang)]) * rad[:, None]
    vel = rng.normal(0, 0.1, (n, 2))
    dest = np.tile(stage, (n, 1))
    v0 = np.full(n, 1.3)
    gr, gc = venue.grid_shape
    hr = int(np.ceil(gr * venue.cell_m / HASH_CELL)) + 2
    hc = int(np.ceil(gc * venue.cell_m / HASH_CELL)) + 2
    hashed = _forces(venue, pos, vel, dest, v0, HASH_CELL, hr, hc)
    allpairs = _forces(venue, pos, vel, dest, v0, 1e7, 1, 1)
    assert np.abs(hashed - allpairs).max() / np.abs(allpairs).max() < 1e-12


def test_agents_push_apart_on_contact(venue):
    p = np.array(venue.stages[0]["pos_m"])
    pos = np.array([p, p + [0.3, 0.0]])                 # bodies overlap (radius 0.25 m)
    zero = np.zeros((2, 2))
    gr, gc = venue.grid_shape
    hr = int(np.ceil(gr * venue.cell_m / HASH_CELL)) + 2
    hc = int(np.ceil(gc * venue.cell_m / HASH_CELL)) + 2
    f = _forces(venue, pos, zero, pos.copy(), np.zeros(2), HASH_CELL, hr, hc)
    assert f[0, 0] < 0 < f[1, 0]


def _corridor():
    occ = np.zeros((30, 60), bool)
    occ[1:29, 1:59] = True
    occ[1:29, 30] = False
    occ[13:17, 30] = True                                # a single gap in the wall
    return occ


def test_flow_field_routes_through_the_gap():
    occ = _corridor()
    flow = compute_flow_field(precompute_distance_field(occ, (15, 55), 1.0, compute_wall_cost_field(occ, 1.0)), 1.0)
    x, y = 5.5, 3.5
    for _ in range(200):
        fx, fy = sample_flow(flow, x, y, 0.0, 0.0, 1.0, 30, 60)
        x, y = x + fx * 0.5, y + fy * 0.5
        assert occ[int(y), int(x)]
    assert abs(x - 55.5) < 2 and abs(y - 15.5) < 2


def test_wall_cost_prefers_corridor_centres():
    cost = compute_wall_cost_field(_corridor(), 1.0)
    assert cost[2, 10] > cost[8, 10] > cost[15, 10] >= 1.0


def test_unreachable_cells_have_no_flow():
    occ = _corridor()
    occ[13:17, 30] = False                               # close the gap
    dist = precompute_distance_field(occ, (15, 55), 1.0)
    assert np.isinf(dist[15, 5])
    assert not compute_flow_field(dist, 1.0)[15, 5].any()
