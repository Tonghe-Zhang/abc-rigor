"""Sequential milestone and solved-contact wrist-visible acquisition tests."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from abc_sim.task_eval.mug_acquisition import MugGraspObserver, SequentialMugGrasps
from abc_sim.task_eval.mug_hanging_geometry import HandleAperture


def test_sequential_distinct_mugs_unlock_by_credited_identity_and_current_grasp():
    ledger = SequentialMugGrasps(3)
    ledger.update(np.array([False, True, False]), np.zeros(3, dtype=bool))
    assert ledger.lock == 1
    np.testing.assert_array_equal(ledger.earned, [False, True, False])
    # Another mug's hang cannot unlock the credited mug.
    ledger.update(np.array([True, False, True]), np.array([True, False, False]))
    np.testing.assert_array_equal(ledger.earned, [False, True, False])
    # An earlier grasp which ended before unlock is not credited retroactively.
    ledger.update(np.zeros(3, dtype=bool), np.array([False, True, False]))
    assert ledger.lock == -1
    np.testing.assert_array_equal(ledger.earned, [False, True, False])
    # Regrasping the same mug never farms, and there is no prescribed ordering.
    ledger.update(np.array([False, True, True]), np.zeros(3, dtype=bool))
    assert ledger.lock == 2
    ledger.update(np.array([True, False, False]), np.array([False, False, True]))
    assert ledger.earned.all()
    for _ in range(5):
        ledger.update(np.ones(3, dtype=bool), np.ones(3, dtype=bool))
    assert ledger.earned.sum() == 3
    assert not SequentialMugGrasps(3).earned.any()


def ring_aperture():
    opening = np.ones((161, 161), dtype=bool)
    return HandleAperture(
        origin=np.array([-0.02, -0.02]),
        resolution=0.00025,
        opening=opening,
        contact_opening=opening,
        x_faces=np.array([-0.008, 0.008]),
    )


def fixture():
    fingers = "".join(
        f'<body name="{arm}_arm" mocap="true" pos="{x} 0 .3">'
        f'<camera name="{arm}" pos=".2 0 0" quat=".5 .5 .5 .5" fovy="58"/>'
        f'<body name="{arm}_link_left_finger" pos="0 -.033 0">'
        f'<geom name="{arm}_pad_l" type="box" size=".006 .006 .010"/></body>'
        f'<body name="{arm}_link_right_finger" pos="0 .033 0">'
        f'<geom name="{arm}_pad_r" type="box" size=".006 .006 .010"/></body></body>'
        for arm, x in (("left", 0), ("right", 1))
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option timestep=".002"/><default><geom friction="1 .01 .001" solref=".005 1"/></default>'
        '<worldbody><geom name="floor" type="plane" size="2 2 .01"/>'
        '<body name="occluder" mocap="true" pos="2 0 0"><geom type="box" size=".005 .06 .06"/></body>'
        + fingers
        + '<body name="mug" pos="0 0 .3"><freejoint/>'
        '<geom type="box" pos="0 0 .024" size=".008 .028 .004" mass=".025"/>'
        '<geom type="box" pos="0 0 -.024" size=".008 .028 .004" mass=".025"/>'
        '<geom type="box" pos="0 -.024 0" size=".008 .004 .020" mass=".025"/>'
        '<geom type="box" pos="0 .024 0" size=".008 .004 .020" mass=".025"/>'
        "</body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("mug").id
    observer = MugGraspObserver(model, np.array([body]), [ring_aperture()], np.array([0.981]), np.array([0, 0, 1]))
    observer.reset(data)
    return model, data, observer


def step(model, data, observer, ticks):
    for _ in range(ticks):
        mujoco.mj_step(model, data)
        observer.observe(data, model.opt.timestep)


def test_native_supported_lift_visible_handle_and_hold():
    model, data, observer = fixture()
    step(model, data, observer, 150)
    assert not observer.eligible.any()  # no lift from the reset height
    mocap = model.body_mocapid[model.body("left_arm").id]
    # Place the constrained test hand and free object at a lifted pose, then
    # require solved forces and uninterrupted native physics to sustain it.
    data.mocap_pos[mocap, 2] += 0.03
    data.qpos[2] += 0.03
    mujoco.mj_forward(model, data)
    step(model, data, observer, 150)
    assert observer.eligible.tolist() == [True]
    assert observer.holding_arm.tolist() == [0]
    assert observer.visible[0, 0]
    assert observer.dwell[0, 0] >= 0.2
    # Blocking the handle in the holding camera resets its qualification.
    blocker = model.body_mocapid[model.body("occluder").id]
    data.mocap_pos[blocker] = [0.1, 0, data.xpos[model.body("mug").id, 2]]
    step(model, data, observer, 1)
    assert not observer.eligible.any()
    assert observer.dwell[0, 0] == 0


@pytest.mark.parametrize("condition", ["same_finger", "other_hand", "support", "no_load", "transient"])
def test_negative_contact_provenance(monkeypatch, condition):
    model, native, observer = fixture()
    body = model.body("mug").id
    mug_geom = next(iter(observer.owners))
    contacts = []
    for name, normal in (("left_pad_l", [0, 1, 0]), ("left_pad_r", [0, -1, 0])):
        contacts.append(
            SimpleNamespace(
                geom1=mug_geom,
                geom2=model.geom(name).id,
                dist=-0.0001,
                frame=np.array([normal, [0, 0, -1], [1, 0, 0]]).ravel(),
            )
        )
    if condition == "same_finger":
        contacts[1].geom2 = contacts[0].geom2
    elif condition == "other_hand":
        contacts[1].geom2 = model.geom("right_pad_r").id
    elif condition == "support":
        contacts.append(
            SimpleNamespace(geom1=mug_geom, geom2=model.geom("floor").id, dist=-0.0001, frame=np.eye(3).ravel())
        )
    data = SimpleNamespace(xpos=native.xpos.copy(), xipos=native.xipos.copy(), contact=contacts, ncon=len(contacts))
    data.xpos[body, 2] += 0.03
    monkeypatch.setattr(observer.views[0], "visible", lambda *args: True)
    monkeypatch.setattr(mujoco, "mj_objectVelocity", lambda m, d, kind, b, out, local: out.fill(0))

    def force(m, d, index, out):
        out[:] = [0 if condition == "no_load" else 2, 0.6, 0, 0, 0, 0]

    monkeypatch.setattr(mujoco, "mj_contactForce", force)
    for _ in range(5 if condition == "transient" else 200):
        observer.observe(data, 0.002)
    assert not observer.eligible.any()


def test_view_rejects_edge_on_offscreen_and_occluded_handles():
    model, data, observer = fixture()
    view = observer.views[0]
    camera = model.camera("left").id
    assert view.visible(data, camera)
    data.cam_xpos[camera] = [0.2, 0.6, 0.3]
    assert not view.visible(data, camera)
    data.cam_xpos[camera] = [0, 0.2, 0.3]
    assert not view.visible(data, camera)
    mujoco.mj_forward(model, data)
    data.mocap_pos[model.body_mocapid[model.body("occluder").id]] = [0.1, 0, 0.3]
    mujoco.mj_forward(model, data)
    assert not view.visible(data, camera)
