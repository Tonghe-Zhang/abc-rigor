"""Scoring for the movable bin in throw_plastic_bottles_in_bin."""

import mujoco
import numpy as np

from abc_sim.task_eval import make_task_evaluator


def test_tipped_bin_cannot_earn_bottle_credit():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="bin_container">
              <freejoint name="bin_joint"/>
              <geom name="bin_bottom" type="cylinder" size=".13 .003"/>
              <geom name="bin_wall_0" type="box" size=".008 .033 .09" pos=".12 0 .093"/>
            </body>
            <body name="bottle_0">
              <freejoint name="bottle_0_joint"/>
              <geom type="sphere" size=".01"/>
            </body>
            <body name="bottle_1">
              <freejoint name="bottle_1_joint"/>
              <geom type="sphere" size=".01"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    evaluator = make_task_evaluator(model, "throw_plastic_bottles_in_bin")
    assert evaluator is not None

    # The bin's opening is local +Z. Both centres sit 5 cm up its axis and turn with it about X.
    angles = np.deg2rad([0, 30, 80, 90, 180, 0])
    poses = np.tile(model.qpos0, (len(angles), 1))
    poses[:, 3] = np.cos(angles / 2)
    poses[:, 4] = np.sin(angles / 2)
    for index, x in enumerate((-0.02, 0.02)):
        adr = model.joint(f"bottle_{index}_joint").qposadr[0]
        poses[:, adr] = x
        poses[:, adr + 1] = -0.05 * np.sin(angles)
        poses[:, adr + 2] = 0.05 * np.cos(angles)
    poses[-1, model.joint("bottle_1_joint").qposadr[0]] = 0.3

    result = evaluator.evaluate_qpos_batch(poses)
    np.testing.assert_array_equal(result.success, [True, True, False, False, False, False])
    np.testing.assert_array_equal(result.reward, [1, 1, 0, 0, 0, 0.5])
    np.testing.assert_array_equal(result.metrics["num_bottles_in_bin"], [2, 2, 0, 0, 0, 1])
    np.testing.assert_allclose(result.metrics["bin_upright_z"], np.cos(angles), atol=1e-6)

    legacy = make_task_evaluator(
        model, "throw_plastic_bottles_in_bin", options={"bin_upright_z_min": -1}
    )
    assert legacy is not None
    np.testing.assert_array_equal(
        legacy.evaluate_qpos_batch(poses).success, [True, True, True, True, True, False]
    )
