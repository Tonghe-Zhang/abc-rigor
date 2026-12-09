"""Functional contact, natural actuation response and retained tong credit."""

from types import SimpleNamespace
from pathlib import Path
import importlib.util
import json
import os
import sys

import mujoco
import numpy as np
import pytest

from abc_tongs_tasks.acquisition import FunctionalTongAcquisition
from abc_tongs_tasks.fast import rigidify_heads


def fixture():
    arms = "".join(
        f'<body name="tongs_arm{side}" pos="0 {sign * 0.04} 0">'
        f'<joint name="tongs_hinge{side}" type="hinge" axis="0 0 {sign}" stiffness=".7" damping=".01"/>'
        f'<geom name="tongs_arm{side}_g" type="box" pos=".08 0 0" size=".065 .0015 .009" mass=".02"/>'
        f'<body name="tongs_fh{side}_h" pos=".2 0 0">'
        '<geom type="box" size=".03 .007 .004" mass=".01"/></body></body>'
        for side, sign in (("L", 1), ("R", -1))
    )
    pads = "".join(
        f'<body name="{arm}_hand" mocap="true" pos="{x} 0 .3">'
        f'<body name="{arm}_tip_left" pos=".08 .051 0">'
        f'<geom name="{arm}_left" type="box" size=".02 .01 .005"/></body>'
        f'<body name="{arm}_tip_right" pos=".08 -.051 0">'
        f'<geom name="{arm}_right" type="box" size=".02 .01 .005"/></body></body>'
        for arm, x in (("left", 0), ("right", 1))
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option timestep=".002"/><default><geom friction="1 .01 .001" solref=".005 1"/></default>'
        '<worldbody><geom name="floor" type="plane" pos="0 0 .29" size="2 2 .1"/>'
        + pads
        + '<body name="tongs" pos="0 0 .3"><freejoint name="tongs_free"/>'
        '<geom name="hub" type="box" size=".01 .01 .01" mass=".02"/>' + arms + "</body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    observer = FunctionalTongAcquisition(model)
    observer.reset(data)
    return model, data, observer


class ControlledContacts:
    """Contact algebra uses native articulated transforms and explicit loads."""

    def __init__(self, monkeypatch):
        self.model, self.native, self.observer = fixture()
        self.data = SimpleNamespace(
            time=0.0,
            xpos=self.native.xpos.copy(),
            xmat=self.native.xmat.copy(),
            xaxis=self.native.xaxis.copy(),
            xanchor=self.native.xanchor.copy(),
        )
        self.conditions = set()

        def force(model, data, index, out):
            out[:] = [0 if "no_load" in self.conditions else 2, -0.6, 0, 0, 0, 0]

        monkeypatch.setattr(mujoco, "mj_contactForce", force)

    def step(self, ticks=1, close=False, lifted=True):
        m, d, o = self.model, self.data, self.observer
        if close:
            for joint in o.hinges:
                self.native.qpos[m.jnt_qposadr[joint]] = -0.02
            for body, sign in zip(o.pad_bodies[0], (1, -1), strict=True):
                m.body_pos[body, 1] -= sign * 0.001
        self.native.qpos[2] = 0.33 if lifted else 0.3
        self.native.mocap_pos[m.body_mocapid[m.body("left_hand").id], 2] = self.native.qpos[2]
        mujoco.mj_forward(m, self.native)
        for name in ("xpos", "xmat", "xaxis", "xanchor"):
            getattr(d, name)[:] = getattr(self.native, name)
        rows = []
        for half, (side, sign, pad) in enumerate((("L", 1, "left_left"), ("R", -1, "left_right"))):
            if "one_half" in self.conditions and half == 1:
                side, sign, half = "L", 1, 0
            geom = m.geom(f"tongs_arm{side}_g").id
            body = o.arms[half]
            rotation = d.xmat[body].reshape(3, 3)
            point = d.xpos[body] + np.array([0.08, sign * 0.0015, 0]) @ rotation.T
            inward = -sign * rotation[:, 1]
            if "head" in self.conditions:
                geom = m.body_geomadr[o.heads[half]]
            if "hinge" in self.conditions:
                point = d.xpos[body]
            if "other_hand" in self.conditions and half == 1:
                pad = "right_right"
            if "same_finger" in self.conditions:
                pad = "left_left"
            rows.append(
                SimpleNamespace(
                    geom1=geom,
                    geom2=m.geom(pad).id,
                    pos=point,
                    frame=np.array([-inward, [0, 0, 1], [1, 0, 0]]).ravel(),
                    dist=-0.0001,
                )
            )
        if "braced" in self.conditions:
            rows.append(
                SimpleNamespace(
                    geom1=m.geom("hub").id,
                    geom2=m.geom("floor").id,
                    pos=np.zeros(3),
                    frame=np.eye(3).ravel(),
                    dist=-0.0001,
                )
            )
        d.contact, d.ncon = rows, len(rows)
        for _ in range(ticks):
            d.time += m.opt.timestep
            o.observe(d)


def test_natural_closing_then_lift_earns_once_and_survives_drop(monkeypatch):
    h = ControlledContacts(monkeypatch)
    h.step(ticks=20, lifted=False)
    assert not h.observer.earned
    h.step(ticks=20, close=True, lifted=False)
    assert h.observer.coupled.tolist() == [True, False]
    assert not h.observer.earned
    h.step(ticks=80)
    assert h.observer.eligible and h.observer.earned
    h.conditions.add("one_half")
    h.step(ticks=20, lifted=False)
    assert not h.observer.eligible and h.observer.earned
    h.observer.reset(h.native)
    assert not h.observer.earned
    assert not h.observer.coupled.any()


@pytest.mark.parametrize("condition", ["one_half", "head", "hinge", "other_hand", "same_finger", "braced", "no_load"])
def test_invalid_grasps_cannot_earn_acquisition(monkeypatch, condition):
    h = ControlledContacts(monkeypatch)
    h.conditions.add(condition)
    h.step()
    h.step(ticks=200, close=True)
    assert not h.observer.earned


def test_static_contacts_and_transient_lift_do_not_certify_actuation(monkeypatch):
    h = ControlledContacts(monkeypatch)
    h.step(ticks=200)
    assert not h.observer.earned
    h.step(ticks=20, close=True)
    assert h.observer.coupled.any()
    assert not h.observer.earned
    h.step(ticks=80, lifted=False)
    assert not h.observer.earned


def test_tick_contract(monkeypatch):
    h = ControlledContacts(monkeypatch)
    h.step()
    with pytest.raises(ValueError, match="every physics tick"):
        h.observer.observe(h.data)


def test_native_contact_forces_couple_closing_then_support_an_unsupported_hold():
    model, data, observer = fixture()
    model.geom_condim[:] = 6
    model.geom_friction[:, 1] = 0.025

    def ticks(count):
        for _ in range(count):
            mujoco.mj_step(model, data)
            observer.observe(data)

    ticks(200)
    for _ in range(250):
        for body, sign in zip(observer.pad_bodies[0], (1, -1), strict=True):
            model.body_pos[body, 1] -= sign * 0.000048
        ticks(1)
    ticks(50)
    assert observer.coupled.tolist() == [True, False]
    assert not observer.earned  # table support cannot earn acquisition
    # Lift the controlled fixture pose; subsequent hold uses native solved
    # friction/load only. This is a contact test, not an executed robot policy.
    data.qpos[2] += 0.03
    mocap = model.body_mocapid[model.body("left_hand").id]
    data.mocap_pos[mocap, 2] += 0.03
    mujoco.mj_forward(model, data)
    ticks(250)
    assert observer.earned


@pytest.mark.parametrize("index", [0, 1])
def test_owned_variant_geometry_couples_and_supports_wide_pad_grasp(monkeypatch, index):
    source = Path(os.environ.get("ABC_SIM_ASSET_SOURCE_TONGS_PICK", ""))
    root = source / "assets_v2/tongs_r3c4" / f"tongs_r3c4_{index:02d}"
    if not (root / "params.json").is_file():
        pytest.skip("Requires an existing local extracted tongs variant; no download.")
    params = json.loads((root / "params.json").read_text())
    for key in tuple(os.environ):
        if key.startswith("TONGS_"):
            monkeypatch.delenv(key)
    for key, value in params["env"].items():
        monkeypatch.setenv(key, str(value))
    source_spec = importlib.util.spec_from_file_location(f"owned_tongs_variant_{index}", root / params["module"])
    module = importlib.util.module_from_spec(source_spec)
    # Asset sources are read-only inputs, including their bytecode cache.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        source_spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, 0.28], size=[2, 2, 0.1])
    module.add_tongs(spec, [0, 0, 0.3], [1, 0, 0, 0])
    rigidify_heads(spec)
    for arm, x in (("left", 1), ("right", 2)):
        hand = spec.worldbody.add_body(name=f"{arm}_hand", pos=[x, 0, 0.3], mocap=True)
        for finger, sign in (("left", 1), ("right", -1)):
            pad = hand.add_body(name=f"{arm}_tip_{finger}", pos=[0, sign * 0.06, 0])
            pad.add_geom(
                name=f"{arm}_{finger}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.012, 0.01, 0.008],
                friction=[1.3, 0.025, 0.0001],
                condim=4,
            )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    observer = FunctionalTongAcquisition(model)
    observer.reset(data)
    assert model.body_subtreemass[observer.root] == pytest.approx(params["env"]["TONGS_MASS"])

    def ticks(count):
        for _ in range(count):
            mujoco.mj_step(model, data)
            observer.observe(data)

    ticks(300)
    points = []
    for half, sign in enumerate((1, -1)):
        body, web = observer.arms[half], observer.webs[half]
        local = model.geom_pos[web].copy()
        local[0] = params["env"]["TONGS_XG"]
        local[1] += sign * model.geom_size[web, 1]
        points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ local)
    midpoint = np.mean(points, axis=0)
    span = np.linalg.norm(points[0] - points[1])
    mocap = model.body_mocapid[model.body("left_hand").id]
    data.mocap_pos[mocap] = midpoint
    for body, sign in zip(observer.pad_bodies[0], (1, -1), strict=True):
        model.body_pos[body, 1] = sign * (span / 2 + 0.0102)
    mujoco.mj_forward(model, data)
    for _ in range(400):
        for body, sign in zip(observer.pad_bodies[0], (1, -1), strict=True):
            model.body_pos[body, 1] -= sign * 0.00001
        ticks(1)
    ticks(300)
    assert observer.coupled.tolist() == [True, False]
    assert not observer.earned
    # Controlled lifted pose followed by 1.2 s of native unsupported hold.
    data.qpos[model.joint("tongs_free").qposadr[0] + 2] += 0.035
    data.mocap_pos[mocap, 2] += 0.035
    mujoco.mj_forward(model, data)
    ticks(600)
    assert observer.earned and observer.eligible
    assert observer.dwell[0] >= 1.0
    data.mocap_pos[mocap, 0] += 1
    ticks(250)
    assert not observer.eligible
    assert observer.earned
