"""Focused contact-history tests for the instance-level tongs lift reward gate."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


class _PackEvaluator:
    """Small test double for the inspected bread_reward._TongsCore contract."""

    def __init__(self, br):
        self.br = br
        self.tongs_root, self.tlift = 0, 0.02
        self.hold_grace = 2
        self.w = (0.1, 0.2, 0.7)
        self.after_reset(None, SimpleNamespace(xpos=np.zeros((1, 3))))

    def after_reset(self, m, d):
        self.tz_rest = float(d.xpos[self.tongs_root][2])
        self.touch = {}
        self.grasp_now = dict.fromkeys(self.br.ROBOT, False)
        self.grasp_ever = dict.fromkeys(self.br.ROBOT, False)
        self.nstep, self._last_hold = 0, -(10**9)
        self.held = self.ever_success = False
        self.failures = []
        self.robot_failed = False
        self.targets = ["0"]
        self.carried, self.progress = 0.0, 0.0

    def after_physics_step(self, m, d):
        self.nstep += 1
        self.touch = {}
        for a, b in d.contacts:
            self.touch.setdefault(a, set()).add(b)
            self.touch.setdefault(b, set()).add(a)
        for arm, (_, tl, tr) in self.br.ROBOT.items():
            g = bool(self.touch.get(tl, set()) & self.br.HANDLE) and bool(self.touch.get(tr, set()) & self.br.HANDLE)
            self.grasp_now[arm] = g
            self.grasp_ever[arm] |= g
        if any(self.grasp_now.values()):
            self._last_hold = self.nstep
        self.held = self.nstep - self._last_hold <= self.hold_grace

    @property
    def terminated(self):
        return bool(self.failures) or self.ever_success

    def _reward(self):
        if self.ever_success:
            return 1.0
        if self.failures:
            return -0.5 if self.robot_failed else 0.0
        if not self.targets:
            return 0.0
        return min(
            self.w[0] * any(self.grasp_ever.values()) + self.w[1] * self.carried + self.w[2] * self.progress,
            0.99,
        )

    def _metrics(self):
        return dict(
            tongs_grasp_now=dict(self.grasp_now),
            tongs_grasp_ever=dict(self.grasp_ever),
            held=self.held,
            failures=list(self.failures),
            terminated=self.terminated,
            steps=self.nstep,
        )


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    from abc_tongs_tasks import _strict_tongs_grasp

    br = SimpleNamespace(
        ROBOT={"left": (10, 11, 12), "right": (20, 21, 22)},
        T_HUB=30,
        T_ARM_L=31,
        T_ARM_R=32,
        T_HEAD_L=33,
        T_HEAD_R=34,
        SUPPORT=(1, 2, 3, 4),
        HANDLE={30, 31, 32},
        _bread=lambda owner: owner >= 100,
    )
    monkeypatch.setitem(sys.modules, "bread_reward", br)
    return _strict_tongs_grasp, br


def _contacts(owners=(31, 31, 32, 32)):
    return [(pad, owner) for pad, owner in zip((11, 12, 21, 22), owners) if owner is not None]


def _step(ev, contacts, height=0.03):
    ev.after_physics_step(None, SimpleNamespace(contacts=contacts, xpos=np.array([[0.0, 0.0, height]])))


@pytest.mark.parametrize(
    "owners",
    [
        (31, 31, 32, 32),
        (32, 32, 31, 31),
    ],
)
def test_both_assignments_require_full_consecutive_hold(gate, owners):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=3)
    for step in range(1, 4):
        _step(ev, _contacts(owners))
        assert ev.stable_run == step
        assert ev.grasp_stable is (step == 3)
        assert ev._reward() == pytest.approx(0.1 if step == 3 else 0.0)
        assert not ev.terminated
    _step(ev, [])
    assert ev.stable_run == 0
    assert ev.grasp_stable
    assert ev._reward() == pytest.approx(0.1)


@pytest.mark.parametrize(
    "owners",
    [
        (31, 31, None, None),
        (None, None, 32, 32),
        (31, 31, 31, 31),
        (32, 32, 32, 32),
        (31, 32, 31, 32),
        (32, 31, 32, 31),
        (30, 30, 30, 30),
        (30, 31, 32, 32),
        (31, 31, 32, 30),
        (33, 33, 34, 34),
        (31, 33, 32, 34),
        (10, 10, 20, 20),
        (None, None, None, None),
    ],
)
def test_invalid_grasps_never_earn_lift_reward(gate, owners):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=2)
    for _ in range(4):
        _step(ev, _contacts(owners))
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    assert ev._reward() == 0.0


@pytest.mark.parametrize("owners", ((31, 31, 32, 32), (32, 32, 31, 31)))
@pytest.mark.parametrize("pads", ((11,), (12,), (21,), (22,), (11, 12), (21, 22), (11, 12, 21, 22)))
def test_gripper_enclosing_both_halves_does_not_qualify(gate, pads, owners):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=2)
    contacts = _contacts(owners)
    assigned = dict(zip((11, 12, 21, 22), owners))
    contacts += [(pad, 32 if assigned[pad] == 31 else 31) for pad in pads]
    for _ in range(4):
        _step(ev, contacts)
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    assert ev._reward() == 0.0


@pytest.mark.parametrize("pad", (11, 12, 21, 22))
def test_losing_any_pad_breaks_hold_without_changing_native_grace(gate, pad):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=3)
    _step(ev, _contacts())
    _step(ev, _contacts())
    _step(ev, [(p, half) for p, half in _contacts() if p != pad])
    assert ev.held
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    _step(ev, _contacts())
    assert ev.stable_run == 1
    assert ev._reward() == 0.0
    _step(ev, [])
    assert ev.held
    assert ev.stable_run == 0
    assert not ev.grasp_stable


@pytest.mark.parametrize("tong_part", (30, 31, 32, 33, 34))
@pytest.mark.parametrize("support", (1, 2, 3, 4, 100, 107))
def test_any_support_or_food_contact_breaks_hold(gate, tong_part, support):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=2)
    _step(ev, _contacts())
    _step(ev, _contacts() + [(tong_part, support)])
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    assert ev._reward() == 0.0
    _step(ev, _contacts())
    assert ev.stable_run == 1
    _step(ev, _contacts())
    assert ev.grasp_stable


@pytest.mark.parametrize("height", (0.0, 0.01, 0.02))
def test_height_must_remain_strictly_above_last_rest_plus_lift(gate, height):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=2)
    ev.tz_rest = 0.4
    _step(ev, _contacts(), height=0.43)
    _step(ev, _contacts(), height=ev.tz_rest + height)
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    _step(ev, _contacts(), height=0.43)
    assert not ev.grasp_stable
    _step(ev, _contacts(), height=0.43)
    assert ev.grasp_stable


@pytest.mark.parametrize("hold_steps", (0, 1, 3))
def test_reset_clears_latch_and_rewrapping_is_idempotent(gate, hold_steps):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=hold_steps)
    assert wrap(ev, hold_steps=100) is ev
    for _ in range(max(1, hold_steps)):
        _step(ev, _contacts())
    assert ev.grasp_stable
    assert ev.stable_run == max(1, hold_steps)
    ev.after_reset(None, SimpleNamespace(xpos=np.zeros((1, 3))))
    assert ev.stable_run == 0
    assert not ev.grasp_stable
    assert ev._reward() == 0.0
    assert not ev._metrics()["tongs_touched"]


@pytest.mark.parametrize("stable", (False, True))
@pytest.mark.parametrize("outcome", ("ongoing", "success", "failure", "robot_failure", "no_targets", "cap"))
def test_other_reward_components_metrics_and_termination_are_preserved(gate, stable, outcome):
    wrap, br = gate
    ev = wrap(_PackEvaluator(br), hold_steps=1)
    _step(ev, _contacts() if stable else _contacts((31, 31, None, None)))
    ev.w, ev.carried, ev.progress = (0.15, 0.25, 0.6), 0.5, 0.4
    if outcome == "success":
        ev.ever_success = True
    elif outcome in ("failure", "robot_failure"):
        ev.failures = ["native_failure"]
        ev.robot_failed = outcome == "robot_failure"
    elif outcome == "no_targets":
        ev.targets = []
    elif outcome == "cap":
        ev.carried = ev.progress = 1.0
    expected = {
        "ongoing": 0.365 + 0.15 * stable,
        "success": 1.0,
        "failure": 0.0,
        "robot_failure": -0.5,
        "no_targets": 0.0,
        "cap": 0.99 if stable else 0.85,
    }[outcome]
    grasp_ever = ev.grasp_ever
    native_metrics = _PackEvaluator._metrics(ev)
    assert ev._reward() == pytest.approx(expected)
    assert ev.grasp_ever is grasp_ever
    assert ev._metrics() == {
        **native_metrics,
        "tongs_grasp_stable": stable,
        "tongs_stable_run_steps": int(stable),
        "tongs_touched": True,
    }


def test_reward_error_restores_native_grasp_history(gate):
    wrap, br = gate
    ev = _PackEvaluator(br)

    def broken_reward():
        assert not any(ev.grasp_ever.values())
        raise RuntimeError("reward failed")

    ev._reward = broken_reward
    wrap(ev, hold_steps=3)
    _step(ev, _contacts())
    grasp_ever = ev.grasp_ever
    with pytest.raises(RuntimeError, match="reward failed"):
        ev._reward()
    assert ev.grasp_ever is grasp_ever
    assert all(ev.grasp_ever.values())
