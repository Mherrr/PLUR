from backend.optimize.schedule import (
    ScheduleOptimizer, _empty_slots, _move_to_slot, _slot_grid, _swap_slots,
)
from backend.sim.macro import MacroModel

from conftest import slot_draw


def test_macro_model_on_fixture(venue, fixture_setlist):
    res = MacroModel().run(fixture_setlist, slot_draw(fixture_setlist), {}, venue.stages, 75000, 80000)
    assert len(res["attendance"]) == 85                     # 15:00-22:00 in 5-minute bins
    assert len(res["risk_windows"]) == 4
    assert res["attendance"][-1]["count"] <= 75000 + 1e-6


def test_moves_preserve_the_roster(venue, fixture_setlist):
    grid = _slot_grid(fixture_setlist, venue.stages)
    empties = _empty_slots(fixture_setlist, grid)
    assert len(grid) == 35 and len(empties) == 1
    moved = _move_to_slot(fixture_setlist, 0, empties[0])
    swapped = _swap_slots(fixture_setlist, 0, 1)
    for sl in (moved, swapped):
        assert sorted(e["artist"] for e in sl) == sorted(e["artist"] for e in fixture_setlist)
        assert len({(e["stage"], e["start"]) for e in sl}) == len(sl)
    assert _empty_slots(moved, grid) != empties


def test_optimizer_reduces_risk_and_respects_locks(venue, fixture_setlist):
    draw = slot_draw(fixture_setlist)
    locked = sorted(draw, key=draw.get, reverse=True)[:5]
    res = ScheduleOptimizer().optimize(
        setlist=fixture_setlist, draw=draw, affinity={}, stages=venue.stages,
        headliners=locked, tickets_sold=75000, max_capacity=80000,
        macro_model=MacroModel(), n_iterations=15, n_jobs=1,
    )
    assert res["risk_after"] < res["risk_before"]
    assert not {c["artist"] for c in res["changes"]} & set(locked)
    out = res["proposed_schedule"]
    assert len({(e["stage"], e["start"]) for e in out}) == len(out)
    assert sorted(e["artist"] for e in out) == sorted(e["artist"] for e in fixture_setlist)
