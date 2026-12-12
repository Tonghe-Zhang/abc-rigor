"""Native crank dispatch through source, compiled and serialized model paths."""

import mujoco
import numpy as np
import pytest

from abc_sim.crank_contact import (
    FINGERS,
    LINKAGES,
    MARKER,
    apply_crank_contact_geometry,
    compile_crank_scene,
    validate_crank_contact_model,
)
from abc_sim.plugins import compile_built_scene


def finger_scene(*, crank=False, omitted=None, wrong_parent=None):
    spec = mujoco.MjSpec()
    for index, (finger, rot, down) in enumerate(LINKAGES):
        if finger == omitted:
            continue
        root = spec.worldbody.add_body(name=finger, pos=[index * 0.1, 0, 0])
        root.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3)
        if crank and rot != omitted:
            parent = spec.worldbody if rot == wrong_parent else root
            rotating = parent.add_body(name=rot)
            if down != omitted:
                parent = spec.worldbody if down == wrong_parent else rotating
                parent.add_body(name=down)
    return spec


def test_shared_linear_finger_names_pass_source_compiled_and_cached_paths(tmp_path):
    spec = finger_scene()
    original_xml = spec.to_xml()
    original = spec.compile()
    apply_crank_contact_geometry(spec)
    assert spec.to_xml() == original_xml
    compiled = compile_crank_scene(spec)
    for field in ("body_parentid", "body_mass", "geom_type", "geom_size"):
        np.testing.assert_array_equal(
            getattr(compiled, field), getattr(original, field)
        )
    assert mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_TEXT, MARKER) == -1
    assert compile_built_scene(None, compiled) is compiled
    validate_crank_contact_model(compile_built_scene(None, spec))
    path = tmp_path / "linear.mjb"
    mujoco.mj_saveModel(compiled, str(path))
    validate_crank_contact_model(mujoco.MjModel.from_binary_path(str(path)))


def test_complete_obsolete_crank_is_still_rejected():
    model = finger_scene(crank=True).compile()
    with pytest.raises(ValueError, match="Obsolete compiled crank"):
        validate_crank_contact_model(model)
    with pytest.raises(ValueError, match="Obsolete compiled crank"):
        compile_built_scene(None, model)


@pytest.mark.parametrize("omitted", [name for linkage in LINKAGES for name in linkage])
def test_partial_crank_topology_fails_source_and_compiled_paths(omitted):
    spec = finger_scene(crank=True, omitted=omitted)
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        apply_crank_contact_geometry(spec)
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        validate_crank_contact_model(spec.compile())


@pytest.mark.parametrize(
    "wrong_parent", [name for _, rot, down in LINKAGES for name in (rot, down)]
)
def test_misparented_crank_linkages_fail_source_and_compiled_paths(wrong_parent):
    spec = finger_scene(crank=True, wrong_parent=wrong_parent)
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        apply_crank_contact_geometry(spec)
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        validate_crank_contact_model(spec.compile())


@pytest.mark.parametrize("evidence", ["marker", "contact"])
@pytest.mark.parametrize("shared_roots", [False, True])
def test_crank_evidence_cannot_disappear_into_noncrank_dispatch(evidence, shared_roots):
    spec = finger_scene() if shared_roots else mujoco.MjSpec()
    if evidence == "marker":
        spec.add_text(name=MARKER, data="obsolete")
    else:
        spec.worldbody.add_geom(
            name=FINGERS[0][2] + "__crank_v3_000",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.01] * 3,
        )
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        apply_crank_contact_geometry(spec)
    with pytest.raises(ValueError, match="native crank body hierarchy"):
        validate_crank_contact_model(spec.compile())


def test_complete_crank_with_stale_marker_is_still_rejected():
    spec = finger_scene(crank=True)
    spec.add_text(name=MARKER, data="obsolete")
    with pytest.raises(ValueError, match="geometry identity mismatch"):
        validate_crank_contact_model(spec.compile())
