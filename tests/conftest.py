"""Shared fixtures. Run from the repo root: python -m pytest"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.venue.loader import load_venue  # noqa: E402

DATA_DIR = REPO / "backend" / "data"


@pytest.fixture(scope="session")
def venue():
    return load_venue("hard_summer_2025", DATA_DIR)


def roster():
    return [l.strip() for l in (REPO / "hsd1.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def build_setlist(v, artists=None, start_hour=15):
    """The benchmark fixture: the HARD Summer Day 1 roster, five sets per hour."""
    artists = artists or roster()
    stage_ids = [s["id"] for s in v.stages]
    out = []
    for i, artist in enumerate(artists):
        slot = i // len(stage_ids)
        out.append({
            "artist": artist, "stage": stage_ids[i % len(stage_ids)],
            "start": f"{(start_hour + slot) % 24:02d}:00",
            "end": f"{(start_hour + slot + 1) % 24:02d}:00",
            "locked": False, "manual": True,
        })
    return out


def slot_draw(setlist):
    """Later slot = higher billing, as the no-API-key fallback assumes."""
    mins = lambda s: int(s[:2]) * 60 + int(s[3:])
    t = [mins(e["start"]) for e in setlist]
    lo, hi = min(t), max(t)
    return {e["artist"]: 0.10 + 0.65 * (mins(e["start"]) - lo) / (hi - lo) for e in setlist}


@pytest.fixture(scope="session")
def fixture_setlist(venue):
    return build_setlist(venue)
