"""Contact-face orientation and mass preservation for curved oval tong leaves."""

import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from abc_tongs_tasks.fast import _face_opposed_sections, orient_oval_heads, rigidify_heads


def _bend(points, side, curvature):
    result = points.copy()
    if curvature:
        angle = curvature * points[:, 0]
        outward = side * points[:, 1]
        result[:, 0] = np.sin(angle) / curvature + outward * np.sin(angle)
        result[:, 1] = side * (
            -(1 - np.cos(angle)) / curvature + outward * np.cos(angle)
        )
    return result


def _grid(side, curvature):
    straight = np.array(
        [[x, -side * 0.02 * x + y, z]
         for x in np.linspace(0, 0.08, 9)
         for y in (-0.012, 0, 0.012)
         for z in (-0.002, 0, 0.002)]
    )
    return straight, _bend(straight, side, curvature)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("curvature", [0, np.deg2rad(12) / 0.08])
def test_broad_face_opposes_closing_direction_without_rotating_centreline(side, curvature):
    straight, points = _grid(side, curvature)
    expected = straight.copy()
    centre = -side * 0.02 * straight[:, 0]
    expected[:, 1] = centre + side * straight[:, 2]
    expected[:, 2] = -side * (straight[:, 1] - centre)
    result = _face_opposed_sections(points, side, curvature, half_width=0.012)
    np.testing.assert_allclose(result, _bend(expected, side, curvature), atol=1e-12)
    # Centre vertices retain their original curved centreline at every station.
    np.testing.assert_allclose(result[4::9], points[4::9], atol=1e-12)
    assert np.ptp(result[:, 2]) == pytest.approx(0.024)


def _elements():
    ids = np.arange(81).reshape(9, 3, 3)
    points = np.array(list(itertools.product(range(9), range(3), range(3))))
    elements = []
    for i, j, k in itertools.product(range(8), range(2), range(2)):
        for permutation in itertools.permutations(range(3)):
            corner = [i, j, k]
            tet = [ids[tuple(corner)]]
            for axis in permutation:
                corner[axis] += 1
                tet.append(ids[tuple(corner)])
            if np.linalg.det(points[tet][1:] - points[tet][0]) < 0:
                tet[1], tet[2] = tet[2], tet[1]
            elements.append(tet)
    return np.asarray(elements)


def _spec():
    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.option.gravity[:] = 0
    curvature = np.deg2rad(12) / 0.08
    for side, sign in (("L", 1), ("R", -1)):
        _, points = _grid(sign, curvature)
        points_text = " ".join(map(str, points.ravel()))
        elements_text = " ".join(map(str, _elements().ravel()))
        xml = (
            '<mujoco><worldbody><body name="h">'
            '<flexcomp name="flex" type="direct" dim="3" dof="full" '
            f'point="{points_text}" element="{elements_text}" mass="0.02">'
            '<elasticity young="2000000" poisson="0.45" damping="0.002"/>'
            '<contact friction="0.9 0.01 0.001" solref="0.004 1" margin="0"/>'
            '<pin id="0 1 2 3 4 5 6 7 8"/>'
            '</flexcomp></body></worldbody></mujoco>'
        )
        frame = spec.worldbody.add_frame(pos=[0, sign * 0.05, 0])
        spec.attach(mujoco.MjSpec.from_string(xml), prefix=f"tongs_fh{side}_", frame=frame)
    params = {
        "variant": {"family": "oval"},
        "env": {"TONGS_HEAD_L": 0.08, "TONGS_HEAD_BEND_DEG": 12},
    }
    return spec, params


@pytest.mark.parametrize("rigid", [False, True])
def test_geometry_stage_and_rigid_model_preserve_mass_and_contact_parameters(rigid):
    spec, params = _spec()
    before = spec.copy()
    stats = orient_oval_heads(spec, params)
    assert set(stats) == {"tongs_fhL_flex", "tongs_fhR_flex"}
    if rigid:
        rigidify_heads(spec)
        rigidify_heads(before)
    model, baseline = spec.compile(), before.compile()
    assert model.nq == baseline.nq
    assert model.nflex == baseline.nflex
    np.testing.assert_allclose(model.body_mass.sum(), baseline.body_mass.sum(), rtol=1e-12)
    if rigid:
        np.testing.assert_array_equal(model.geom_friction, baseline.geom_friction)
        np.testing.assert_array_equal(model.geom_solref, baseline.geom_solref)
        np.testing.assert_array_equal(model.geom_margin, baseline.geom_margin)
    else:
        np.testing.assert_array_equal(model.flex_friction, baseline.flex_friction)
        np.testing.assert_array_equal(model.flex_solref, baseline.flex_solref)
        np.testing.assert_array_equal(model.flex_margin, baseline.flex_margin)
    if rigid:
        data = mujoco.MjData(model)
        for _ in range(30):
            mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all()
        assert not any(w.number for w in data.warning)


def test_section_rotation_preserves_tetrahedron_orientation():
    for side in (-1, 1):
        _, points = _grid(side, np.deg2rad(12) / 0.08)
        corrected = _face_opposed_sections(points, side, np.deg2rad(12) / 0.08, half_width=0.018)
        determinants = []
        for vertices in (points, corrected):
            tet = vertices[_elements()]
            determinants.append(np.linalg.det(tet[:, 1:] - tet[:, :1]))
        assert np.all(np.abs(determinants[1]) > 1e-12)
        np.testing.assert_array_equal(np.sign(determinants[0]), np.sign(determinants[1]))


def test_narrow_steel_geometry_is_untouched():
    spec, params = _spec()
    params["variant"]["family"] = "narrow"
    before = spec.to_xml()
    assert orient_oval_heads(spec, params) == {}
    assert spec.to_xml() == before


def test_missing_or_unexpected_head_fails_loudly():
    spec, params = _spec()
    spec.delete(spec.flex("tongs_fhR_flex"))
    with pytest.raises(ValueError, match="missing tetrahedral"):
        orient_oval_heads(spec, params)


def test_non_grid_geometry_is_rejected():
    _, points = _grid(1, 0)
    with pytest.raises(ValueError, match="uniform vertex grids"):
        _face_opposed_sections(points[:-1], 1, 0, half_width=0.018)


def test_declared_paddle_width_is_independent_of_jaw_clearance():
    spec, params = _spec()
    stats = orient_oval_heads(spec, params, {"TONGS_PW": 0.021})
    for head in stats.values():
        assert head["after_extent"][2] == pytest.approx(0.042)
