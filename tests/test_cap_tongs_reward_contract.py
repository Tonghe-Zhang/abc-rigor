"""Reward-history regressions using controlled contacts; no scenes or assets are downloaded."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest


@pytest.fixture
def plugins(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    return importlib.import_module("abc_cap_tasks"), importlib.import_module("abc_tongs_tasks")


def rotation(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Contacts:
    def __init__(self, contacts):
        self.rows = contacts
        self.geom1 = np.array([c.geom1 for c in contacts], dtype=int)
        self.geom2 = np.array([c.geom2 for c in contacts], dtype=int)

    def __getitem__(self, index):
        return self.rows[index]


class CapHistory:
    def __init__(self, cap, monkeypatch, n=1, tethered=False):
        self.cap = cap
        pads = "".join(
            f'<body name="pad_{arm}_tip_{side}" pos="-2 {i} 1">'
            f'<geom name="{arm}_{side}" type="sphere" size=".01"/></body>'
            for i, (arm, side) in enumerate(
                (("left", "left"), ("left", "right"), ("right", "left"), ("right", "right"))
            )
        )
        objects = "".join(
            f'<body name="obj_jar{i}" pos="{i * 0.2} 0 .08"><freejoint/>'
            f'<geom name="jar{i}" type="cylinder" size=".03 .05" mass=".1"/>'
            f'<geom name="ridge{i}" type="box" pos=".03 0 .05" size=".002 .002 .002" priority="2"/>'
            '</body>'
            f'<body name="lid{i}" pos="{i * 0.2} 0 .14"><freejoint/>'
            f'<geom name="lid{i}" type="cylinder" size=".03 .01" mass=".02"/>'
            f'<geom name="lug{i}" type="box" pos=".03 0 -.01" size=".002 .002 .002" priority="2"/>'
            f'<geom name="lid{i}_skirt0" type="box" pos=".032 0 -.01" size=".001 .032 .01"/>'
            f'<geom name="lid{i}_skirt1" type="box" pos="-.032 0 -.01" size=".001 .032 .01"/>'
            f'<geom name="lid{i}_skirt2" type="box" pos="0 .032 -.01" size=".032 .001 .01"/>'
            f'<geom name="lid{i}_skirt3" type="box" pos="0 -.032 -.01" size=".032 .001 .01"/>'
            '</body>'
            for i in range(n + 1)
        )
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep=".02"/><worldbody>'
            '<body name="play_table"><geom name="table" type="box" size="1 1 .03"/></body>'
            + pads
            + objects
            + "</worldbody></mujoco>"
        )
        native = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, native)
        containers = [
            dict(
                body=f"obj_jar{i}",
                bid=self.model.body(f"obj_jar{i}").id,
                lid_bid=self.model.body(f"lid{i}").id,
                group={self.model.body(f"obj_jar{i}").id},
                family="tethered" if tethered else "bottle",
                variant="fixture",
                free_deg=90.0,
            )
            for i in range(n + 1)
        ]
        self.ev = cap.CapEvaluator(self.model, containers, list(range(n)), table_z=0.03)
        self.ev.after_reset(self.model, native)
        self.data = SimpleNamespace(
            time=0.0,
            xpos=native.xpos.copy(),
            xipos=native.xipos.copy(),
            xmat=native.xmat.copy(),
            ncon=0,
            contact=Contacts([]),
        )
        self.velocities = {}
        self.loads = []
        monkeypatch.setattr(cap.mujoco, "mj_objectVelocity", self.velocity)
        monkeypatch.setattr(cap.mujoco, "mj_contactForce", self.force)

    def velocity(self, model, data, kind, body, out, local):
        out[:] = self.velocities.get(body, np.zeros(6))

    def force(self, model, data, index, out):
        out[:] = [self.loads[index], 0, 0, 0, 0, 0]

    def rotate(self, index, lid_degrees, jar_degrees=0):
        c = self.ev.cs[index]
        self.data.xmat[c["lid_bid"]] = rotation(lid_degrees).ravel()
        self.data.xmat[c["bid"]] = rotation(jar_degrees).ravel()

    def lift_lid(self, index):
        lid = self.ev.cs[index]["lid_bid"]
        self.data.xpos[lid, 2] += 0.03
        self.data.xipos[lid, 2] += 0.03

    def step(self, contacts=(), steps=1, load=1.0):
        rows = [
            SimpleNamespace(
                geom1=self.model.geom(a).id,
                geom2=self.model.geom(b).id,
                frame=np.array([0, 0, 1, 0, 1, 0, 1, 0, 0]),
                pos=np.array([0, 0, 0.03]),
            )
            for a, b in contacts
        ]
        self.data.contact, self.data.ncon = Contacts(rows), len(rows)
        self.loads = [load] * len(rows)
        for _ in range(steps):
            self.data.time += self.model.opt.timestep
            self.ev.after_physics_step(self.model, self.data)
        return self.ev.evaluate()

    def grasp(self, index=0):
        return [
            (f"ridge{index}", f"lug{index}"),
            (f"lid{index}", "left_left"),
            (f"lid{index}", "left_right"),
            (f"jar{index}", "right_left"),
            (f"jar{index}", "right_right"),
        ]

    def open(self, index=0):
        self.step(self.grasp(index))
        self.rotate(index, 91)
        self.step(self.grasp(index))
        self.lift_lid(index)
        self.step(self.grasp(index)[1:], steps=5)


def test_cap_approved_weights_release_requirements_and_retention(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    assert h.step([("table", "jar0")], steps=20).scalar_reward() == 0
    h.open()
    assert h.ev.target_score(0) == pytest.approx(0.7)
    # Landing the lid cannot award the bottle component or short-circuit success.
    result = h.step([("table", "lid0"), ("jar0", "right_left")], steps=10)
    assert result.scalar_reward() == pytest.approx(0.8)
    assert not result.scalar_success()
    result = h.step([("table", "jar0")], steps=10)
    assert result.scalar_reward() == pytest.approx(1)
    assert result.scalar_success()
    h.ev._fail("opened_wrong_container:other", robot=True)
    h.ev._fail("lid_off_table")
    h.ev._fail("target_knocked_over")
    assert h.step().scalar_reward() == pytest.approx(1)


def test_cap_twist_requires_thread_engagement_and_cannot_be_farmed(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.rotate(0, 47, 47)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == 0
    h.rotate(0, 93, 47)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)
    # Tighten and unscrew to the same angle: retained peak, no repeated payment.
    for _ in range(3):
        h.rotate(0, 47, 47)
        h.step(h.grasp())
        h.rotate(0, 93, 47)
        h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)
    # Off-thread rotation and the first re-engaged observation are excluded.
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xpos[lid, 2] += 0.0045
    h.rotate(0, 140, 47)
    h.step()
    h.data.xpos[lid, 2] -= 0.0045
    h.rotate(0, 170, 47)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)
    h.rotate(0, 216, 47)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)
    h.lift_lid(0)
    h.step(steps=5)
    assert h.ev.free[0]
    for angle in (260, 300, 350, 400, 450):
        h.rotate(0, angle, 47)
        h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)


@pytest.mark.parametrize("condition", ["held", "tilted", "fast", "spinning", "off_table", "unloaded"])
def test_cap_bottle_release_requires_stable_independent_support(plugins, monkeypatch, condition):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.open()
    contacts = [("table", "jar0")]
    c = h.ev.cs[0]
    if condition == "held":
        contacts.append(("jar0", "right_left"))
    elif condition == "tilted":
        h.data.xmat[c["bid"]] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).ravel()
    elif condition in ("fast", "spinning"):
        v = np.zeros(6)
        v[3 if condition == "fast" else 0] = 1
        h.velocities[c["bid"]] = v
    elif condition == "off_table":
        contacts = []
    h.step(contacts, steps=20, load=0 if condition == "unloaded" else 1)
    assert not h.ev.bottle_released_t[0]
    assert h.ev.target_score(0) == pytest.approx(0.7)


def test_cap_other_hand_hold_is_simultaneous_and_initial_release_is_zero(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step([("jar0", "right_left"), ("jar0", "right_right")])
    assert h.ev.target_score(0) == 0
    h.step([("table", "jar0")], steps=20)
    assert not h.ev.bottle_released_t[0]
    h.step([("lid0", "left_left"), ("lid0", "left_right"), ("jar0", "left_left"), ("jar0", "left_right")])
    assert h.ev.target_score(0) == pytest.approx(0.05)
    h.step(h.grasp())
    assert h.ev.target_score(0) == pytest.approx(0.1)


def test_cap_wrong_container_and_tipping_do_not_poison_multitarget_progress(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch, n=2)
    h.step(h.grasp(2))
    h.lift_lid(2)
    h.step(steps=5)
    assert h.ev.failures and not h.ev.terminated
    h.open(0)
    h.step([("table", "lid0"), ("table", "jar0")], steps=10)
    assert h.ev.evaluate().scalar_reward() == pytest.approx(0.5)
    h.ev._fail("target_knocked_over")
    h.ev._fail("lid_off_table")
    h.open(1)
    h.step([("table", "lid1"), ("table", "jar1")], steps=10)
    assert h.ev.evaluate().scalar_reward() == pytest.approx(1)
    assert h.ev.evaluate().scalar_success()


def test_cap_tethered_release_still_requires_robot_release_and_stillness(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch, tethered=True)
    h.open()
    h.step([("lid0", "left_left")], steps=10)
    assert not h.ev.landed_t[0]
    h.step(steps=10)
    assert h.ev.landed_t[0]
    assert h.ev.target_score(0) == pytest.approx(0.8)
    assert not h.ev.ever_success


def test_cap_release_dwell_restarts_after_disturbance_and_reset_clears_progress(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.open()
    h.step([("table", "jar0")], steps=9)
    assert not h.ev.bottle_released_t[0]
    h.step([("jar0", "right_left")])
    h.step([("table", "jar0")], steps=9)
    assert not h.ev.bottle_released_t[0]
    h.step([("table", "jar0")])
    assert h.ev.bottle_released_t[0]
    h.ev.reset_counters()
    assert h.ev.evaluate().scalar_reward() == 0
    assert not h.ev.ever_success


def test_cap_landing_and_historical_success_do_not_short_circuit_components(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.ev.landed_t[0] = True
    h.ev.ever_success = True
    assert h.ev.evaluate().scalar_reward() == pytest.approx(0.1)


@pytest.mark.parametrize("n", [1, 2])
def test_cap_reward_components_preserve_weighted_target_average(plugins, monkeypatch, n):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch, n=n)
    assert all(value == 0 for value in h.ev.evaluate().metrics["reward_components"].values())
    h.open(0)
    result = h.step([("table", "lid0"), ("jar0", "right_left")], steps=10)
    components = result.metrics["reward_components"]
    assert components == pytest.approx(
        {
            "pinch": 0.05 / n,
            "hold": 0.05 / n,
            "twist": 0.5 / n,
            "detach": 0.1 / n,
            "bottle_release": 0,
            "lid_release": 0.1 / n,
        }
    )
    assert all(type(value) is float and np.isfinite(value) for value in components.values())
    assert sum(components.values()) == pytest.approx(result.scalar_reward())


@pytest.fixture
def tong_reward_class(plugins):
    _, tongs = plugins
    source = os.environ.get("ABC_SIM_ASSET_SOURCE_TONGS_PICK")
    if source is None:
        base = os.environ.get("ABC_SIM_ASSET_SOURCE")
        source = str(Path(base) / tongs.PACKS["pick"].archive) if base else ""
    path = Path(source) / "code/sim4/bread_reward.py"
    if not path.is_file():
        pytest.skip("Set a local extracted tongs pack to exercise the inherited contact observer; no download.")
    spec = importlib.util.spec_from_file_location("_test_tongs_pack_reward", path)
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    recep = importlib.import_module("abc_tongs_tasks.recep")
    return recep._evaluator_class(pack), pack


class TongHistory:
    def __init__(self, evaluator_class, pack, n):
        self.pack = pack
        self.model = object()
        self.data = SimpleNamespace(
            time=0.0,
            points={str(i): np.array([0.1 * i, 0, 0.05]) for i in range(n + 1)},
            xpos=np.array([[0.0, 0, 0.05], [1.0, 0, 0]]),
            xmat=np.tile(np.eye(3).ravel(), (2, 1)),
            owners=np.empty((0, 2), dtype=int),
        )
        self.ev = evaluator_class(targets=list(range(n)), bag_half=(0.2, 0.2, 0.2), settle_steps=2)
        self.ev._m = self.model
        self.ev.breads = {str(i): {} for i in range(n + 1)}
        self.ev.table_id, self.ev.bag_body, self.ev.tongs_root = -1, 1, 0
        self.ev.robot_present = True
        self.ev._centre = lambda d, key: d.points[key].copy()
        self.ev._owners = lambda d: d.owners
        acquisition = SimpleNamespace(earned=False, reset=lambda d: None, observe=lambda d: None)
        acquisition.metrics = lambda: {"functional_acquisition_earned": acquisition.earned}
        with patch("abc_tongs_tasks.recep.FunctionalTongAcquisition", return_value=acquisition):
            self.ev.after_reset(self.model, self.data)
        self.placed = set()

    def step(self, contacts=(), steps=1):
        b = self.pack
        self.data.owners = np.asarray(
            [
                (b.ROBOT["left"][1], b.T_HUB),
                (b.ROBOT["left"][2], b.T_HUB),
                (b.BAG, b.ENV),
                *((b.BREAD0 + int(k), b.BAG) for k in self.placed),
                *contacts,
            ],
            dtype=int,
        )
        for _ in range(steps):
            self.data.time += 0.02
            self.ev.after_physics_step(self.model, self.data)
        return self.ev.evaluate_model_data(self.model, self.data)

    def lift(self, key=0):
        b, key = self.pack, str(key)
        self.data.points[key][2] += 0.04
        return self.step([(b.BREAD0 + int(key), b.T_HEAD_L), (b.BREAD0 + int(key), b.T_HEAD_R)])

    def place(self, key=0):
        b, key = self.pack, str(key)
        self.data.points[key] = np.array([1.0, 0.03 * int(key), 0.1])
        self.step([(b.BREAD0 + int(key), b.T_HEAD_L), (b.BREAD0 + int(key), b.T_HEAD_R)])
        self.placed.add(key)
        return self.step(steps=3)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tongs_normalized_first_lifts_current_placement_and_no_tool_bonus(tong_reward_class, n):
    cls, b = tong_reward_class
    h = TongHistory(cls, b, n)
    assert h.step().scalar_reward() == 0
    for k in range(n):
        assert h.lift(k).scalar_reward() == pytest.approx(0.8 * (k + 0.5) / n)
        assert h.lift(k).scalar_reward() == pytest.approx(0.8 * (k + 0.5) / n)
        assert h.place(k).scalar_reward() == pytest.approx(0.8 * (k + 1) / n)
    assert h.ev.ever_success and not h.ev.terminated
    h.placed.remove("0")
    h.data.points["0"] = np.array([0.0, 0, 0.05])
    result = h.step([(b.BREAD0, b.ENV)])
    assert result.scalar_reward() == pytest.approx(0.8 - 0.4 / n)
    assert not result.scalar_success()
    assert not result.metrics["task_terminated"]
    components = result.metrics["reward_components"]
    assert components == pytest.approx({"acquisition": 0.0, "lift": 0.4, "placement": 0.4 - 0.4 / n})
    assert all(type(value) is float and np.isfinite(value) for value in components.values())
    assert sum(components.values()) == pytest.approx(result.scalar_reward())


def test_tongs_wrong_object_drop_and_hand_transfer_allow_target_recovery(tong_reward_class):
    cls, b = tong_reward_class
    h = TongHistory(cls, b, 2)
    assert h.lift(2).scalar_reward() == 0
    assert h.ev.failures and not h.ev.terminated
    h.lift(0)
    h.place(0)
    # Direct-hand transport cannot become valid merely by handing it to the tongs in midair.
    h.data.points["1"][2] += 0.1
    h.step([(b.BREAD0 + 1, b.ROBOT["left"][1])])
    assert h.lift(1).scalar_reward() == pytest.approx(0.4)
    assert h.place(1).scalar_reward() == pytest.approx(0.4)
    h.placed.remove("1")
    h.data.points["1"] = np.array([0.1, 0, 0.05])
    h.step([(b.BREAD0 + 1, b.ENV)])
    assert h.lift(1).scalar_reward() == pytest.approx(0.6)
    # A dropped genuine lift retains credit, but placement needs renewed transport provenance.
    h.data.points["1"][2] = 0.05
    h.step([(b.BREAD0 + 1, b.ENV)])
    assert h.ev._reward() == pytest.approx(0.6)
    h.lift(1)
    assert h.place(1).scalar_reward() == pytest.approx(0.8)
    assert not h.ev.terminated


def test_tongs_acquisition_component_combines_with_target_use_without_farming(tong_reward_class):
    cls, pack = tong_reward_class
    h = TongHistory(cls, pack, 1)
    h.ev.acquisition.earned = True
    assert h.step().scalar_reward() == pytest.approx(0.2)
    assert h.lift().scalar_reward() == pytest.approx(0.6)
    result = h.place()
    assert result.scalar_reward() == pytest.approx(1)
    assert result.metrics["functional_acquisition_earned"] is True
    for _ in range(3):
        assert h.step().scalar_reward() == pytest.approx(1)
    h.placed.clear()
    h.data.points["0"] = np.array([0, 0, 0.05])
    result = h.step([(pack.BREAD0, pack.ENV)])
    assert result.scalar_reward() == pytest.approx(0.6)
    assert result.metrics["reward_components"]["acquisition"] == pytest.approx(0.2)


@pytest.mark.parametrize("kind", ["tongs", "cap"])
def test_plugin_surface_incidents_identity_mapping_and_finite_horizon(plugins, monkeypatch, kind):
    cap, tongs = plugins
    module, cls = (tongs, tongs.TongsAbcEnv) if kind == "tongs" else (cap, cap.CapAbcEnv)
    result_type = module.TaskEvalResult
    ev = SimpleNamespace(
        ever_success=False,
        failures=[{"why": "recoverable", "robot": True}],
        after_physics_step=lambda m, d: None,
    )
    result = result_type(np.array([0.4]), np.array([False]), {"robot_touch_failure": False})
    ev.evaluate = lambda: result
    ev.evaluate_model_data = lambda m, d: result
    env = cls.__new__(cls)
    model = SimpleNamespace(nu=0)
    data = SimpleNamespace(time=0.0, ctrl=np.zeros(0))
    if kind == "tongs":
        env.task = SimpleNamespace(evaluator=ev, model=model, data=data, t0=0.0, last=result, directive={})
        env.mode, env.kind, env.task_name = "pp", "pp", "tongs_pick_place"
        env._grip = np.zeros(0, dtype=int)
    else:
        env.evaluator, env.model, env.data, env.t0 = ev, model, data, 0.0
        env.act_ids = env.grip_idx = np.zeros(0, dtype=int)
        env.scene, env.fixture_present = {"swaps": [], "adds": []}, False
    env._gdelay = SimpleNamespace(ids=np.zeros(0, dtype=int), step=lambda d, c: None)
    env._ctrl, env._obs = lambda action: np.zeros(0), lambda: {}
    env.cur_step, env.seed, env.prompt = 0, 0, "fixture"
    env.variant = None
    env.max_seconds, env.term_success, env.term_failure = 0.04, True, True
    env.reward_mode = "shaped01"
    assert env.task_runtime is None
    monkeypatch.setattr(module.mujoco, "mj_step", lambda m, d: setattr(d, "time", d.time + 0.02))
    assert env._map_reward(0) == 0
    assert not env._done()
    assert not env.evaluate_task().metrics["task_terminated"]
    _, reward, terminated, truncated, _ = env.step([])
    assert reward == pytest.approx(0.4)
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step([])
    assert not terminated and truncated
    assert not info["task_failed"]
    assert info["physical_gripper"] == "linear"
    assert info["station_camera_variant"] is None
    if kind == "cap":
        env.variant = SimpleNamespace(name="abc_crank")
        assert env._info()["physical_gripper"] == "linear"
        assert env._info()["station_camera_variant"] == "abc_crank"
    data.time, env.cur_step = 0.0, 0
    env.apply_action([], physics_steps=100)
    assert env.cur_step == 2
    assert env._info()["time_limit_reached"]
    assert not env._info()["task_failed"]
    ev.ever_success = True
    assert env._done() is (kind == "cap")


def test_plugin_registrations_declare_factory_owned_scoring(plugins, monkeypatch):
    tasks = []
    for module in plugins:
        monkeypatch.setattr(module, "register_task", lambda task, **kwargs: tasks.append(task))
        module.register()
    assert {task.env_task for task in tasks} == {"open_cap", "tongs_pick_place"}
    assert all(task.provides_task_evaluation and task.env_factory for task in tasks)


@pytest.mark.parametrize("max_seconds", [0, -1, float("inf"), float("nan")])
def test_plugin_horizons_must_be_finite_positive(plugins, max_seconds):
    cap, tongs = plugins
    with pytest.raises(ValueError, match="finite and positive"):
        cap.CapAbcEnv(max_seconds=max_seconds)
    with pytest.raises(ValueError, match="finite and positive"):
        tongs.TongsAbcEnv("pp", max_seconds=max_seconds)
