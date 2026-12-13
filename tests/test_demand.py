from backend.demand.service import DemandService, parse_set_name
from backend.main import _ensure_varied_draw


def test_b2b_sets_split_but_names_with_x_survive():
    assert parse_set_name("DJ Seinfeld B2B Luuk van Dijk") == ["DJ Seinfeld", "Luuk van Dijk"]
    assert parse_set_name("Fred again.. x Four Tet") == ["Fred again..", "Four Tet"]
    assert parse_set_name("X Ambassadors") == ["X Ambassadors"]


def test_composite_draw_is_scaled_to_unit_range(tmp_path):
    svc = DemandService(tmp_path)
    raw = {
        "big":   {"listeners": 9_000_000, "playcount": 400_000_000, "tm_capacity": 20000},
        "mid":   {"listeners": 1_000_000, "playcount": 20_000_000, "tm_capacity": 3000},
        "small": {"listeners": 50_000, "playcount": 500_000, "tm_capacity": 0},
    }
    draw = svc._composite_draw(list(raw), raw, {"big": 3})
    assert draw["big"] == 1.0 and draw["small"] == 0.0 and 0 < draw["mid"] < 1


def test_affinity_matrix_is_symmetric(tmp_path):
    svc = DemandService(tmp_path)
    raw = {"a": {"affinity_scores": {"b": 0.7, "zz": 0.9}}, "b": {"affinity_scores": {}}}
    m = svc._affinity_matrix(["a", "b"], raw)
    assert m["a"]["b"] == m["b"]["a"] == 0.7 and "zz" not in m["a"]


def test_uniform_draw_falls_back_to_slot_position():
    # With no Last.fm key every artist scores 0.5, which used to leave the optimizer inert.
    setlist = [{"artist": a, "start": s} for a, s in (("early", "15:00"), ("mid", "18:00"), ("late", "21:00"))]
    out = _ensure_varied_draw({"early": 0.5, "mid": 0.5, "late": 0.5}, setlist)
    assert out["early"] == 0.10 and out["late"] == 0.75 and out["early"] < out["mid"] < out["late"]
    varied = {"early": 0.2, "mid": 0.9, "late": 0.4}
    assert _ensure_varied_draw(varied, setlist) == varied
