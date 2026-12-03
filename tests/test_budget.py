"""LlmBudget: shared hourly/daily cap on language-model calls for the public demo."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budget import LlmBudget  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def test_hourly_cap_then_window_slides():
    clock = Clock()
    b = LlmBudget(per_hour=2, per_day=100, clock=clock)
    assert b.take() and b.take()
    assert not b.take()
    clock.t += 3601
    assert b.take()


def test_daily_cap():
    clock = Clock()
    b = LlmBudget(per_hour=100, per_day=3, clock=clock)
    for _ in range(3):
        assert b.take()
        clock.t += 3700                  # always a fresh hour
    assert not b.take()
    clock.t += 86400
    assert b.take()


def test_refused_calls_are_not_counted():
    clock = Clock()
    b = LlmBudget(per_hour=1, per_day=100, clock=clock)
    assert b.take()
    for _ in range(5):
        assert not b.take()
    clock.t += 3601
    assert b.take()
