"""Cap reset and hold use the standard home without moving scene objects."""

from pathlib import Path

import mujoco
import numpy as np
import pytest


def test_home_reset_preserves_objects_and_clears_delayed_commands(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    monkeypatch.delenv("DEPLOY_INIT_Q", raising=False)
    import abc_hw
    from abc_cap_tasks import CapAbcEnv
    from abc_sim.config import get_i2rt_sim_config

    bodies, actuators = [], []
    for i in range(14):
        kind, bounds = ("slide", "0 .05") if i in (6, 13) else ("hinge", "-3 3")
        bodies.append(f'<body><joint name="j{i}" type="{kind}"/><geom size=".01"/></body>')
        actuators.append(f'<position joint="j{i}" ctrlrange="{bounds}"/>')
    env = CapAbcEnv.__new__(CapAbcEnv)
    env.model = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body pos="1 2 3"><freejoint/><geom size=".02"/></body>
      {''.join(bodies)}
    </worldbody><actuator>{''.join(actuators)}</actuator></mujoco>
    """)
    env.data = mujoco.MjData(env.model)
    env.act_ids = np.arange(14)
    env.qadr = env.model.jnt_qposadr[env.model.actuator_trnid[:, 0]]
    env.grip_idx = np.array([6, 13])
    env.grip_scale = .0475
    env.joint_offset = np.full(14, .01)
    env.joint_offset[env.grip_idx] = [-.04, -.0362]
    env.act_bias = np.full(14, .001)
    env._gdelay = abc_hw.GripperDelay([6, 13], .06, .002)
    home = np.concatenate([get_i2rt_sim_config().robots[side].init_q for side in ("left", "right")])
    object_qpos = env.data.qpos[:7].copy()
    for _ in range(2):
        env._reset_robot_home()
        np.testing.assert_allclose(env.get_state(), home)
        np.testing.assert_allclose(env._ctrl(env.hold_action()), env.data.ctrl)
        np.testing.assert_array_equal(env.data.qpos[:7], object_qpos)
        assert env._gdelay.buf is None
        hold = env.hold_action()
        hold[:] = 0
        np.testing.assert_array_equal(env.hold_action(), home)
        env._gdelay.step(env.data, [0, 0])
        env.data.qpos[env.qadr] = 0

    monkeypatch.setenv("DEPLOY_INIT_Q", str([10.] * 14))
    with pytest.raises(ValueError, match="home pose"):
        env._reset_robot_home()
