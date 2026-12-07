"""Physical and replay boundaries of the tapered marker assets."""

import xml.etree.ElementTree as ET
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.assets.marker_cap import (
    MarkerCapDesign,
    build_marker_cap,
    make_object_model_xml,
    sample_design,
)


@pytest.mark.parametrize("seed", [None, 0, 3, 7])
def test_taper_is_the_same_visible_and_collision_mesh_with_preserved_dimensions(seed):
    design = MarkerCapDesign() if seed is None else sample_design(seed)
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(design))
    collider = model.geom("marker_collar_collision")
    visual = model.geom("marker_collar_collision_visual")
    assert collider.type == mujoco.mjtGeom.mjGEOM_MESH
    assert collider.dataid == visual.dataid
    np.testing.assert_array_equal(collider.pos, visual.pos)
    np.testing.assert_array_equal(collider.quat, visual.quat)
    assert collider.contype == 1 and visual.contype == 0
    assert model.site("marker_nose_base").size[0] == pytest.approx(design.nose_radius)
    assert model.site("marker_nose_end").size[0] == pytest.approx(design.nose_tip_radius)
    assert design.nose_tip_radius < 0.7 * design.nose_radius
    assert model.site("marker_nose_end").pos[2] == pytest.approx(design.nose_length)
    assert model.site("marker_tip").pos[2] == pytest.approx(design.insertion_depth)
    assert model.site("marker_rear").pos[2] == pytest.approx(design.insertion_depth - design.marker_length)
    assert model.body("marker_body").mass[0] == pytest.approx(design.marker_mass, abs=1e-12)
    assert model.body("marker_cap").mass[0] == pytest.approx(design.cap_mass, abs=1e-12)
    assert np.all(model.body("marker_body").inertia > 0)
    assert model.site("cap_inner_end").pos[2] - model.site("marker_tip").pos[2] == pytest.approx(
        design.nib_end_clearance
    )


@pytest.mark.parametrize("seed", [None, 0, 3, 7])
def test_nose_contact_follows_taper_instead_of_enclosing_cylinder(seed):
    design = MarkerCapDesign() if seed is None else sample_design(seed)
    root = ET.fromstring(make_object_model_xml(design))
    marker = root.find("./worldbody/body[@name='marker_body']")
    marker.set("pos", "0 0 1.5")
    marker.set("quat", "1 0 0 0")
    root.find("./worldbody/body[@name='marker_cap']").set("pos", "2 0 1.5")
    radius = (design.nose_radius + design.nose_tip_radius) / 2
    probe = ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="taper_probe",
        type="sphere",
        size="0.00025",
        pos=f"{radius + 0.0007} 0 {1.5 + design.nose_length / 2}",
    )
    assert radius + 0.0007 < design.nose_radius

    def contacts():
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        pair = {model.geom("marker_collar_collision").id, model.geom("taper_probe").id}
        return [float(contact.dist) for contact in data.contact if {contact.geom1, contact.geom2} == pair]

    assert not contacts(), "The old enclosing cylinder must not survive as invisible collision geometry."
    probe.set("pos", f"{radius + 0.00010} 0 {1.5 + design.nose_length / 2}")
    assert min(contacts()) < 0, "A probe intersecting the actual cone must produce real contact."


def test_print_and_smooth_cap_shell_are_explicitly_visual_only():
    design = MarkerCapDesign()
    assets, bodies = build_marker_cap(design)
    assert not any(asset.tag == "texture" and asset.get("builtin") == "checker" for asset in assets)
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(design))
    for name in ("marker_label_visual", "marker_label_ink_visual", "cap_shell_visual", "cap_clip_visual"):
        geom = model.geom(name)
        assert geom.contype == geom.conaffinity == 0
        assert geom.group == 2
        element = next(geom for body in bodies for geom in body.findall("geom") if geom.get("name") == name)
        assert element.get("mass") == "0"
    assert design.metadata()["clip_collision"] is False
    assert sum(model.geom(f"cap_wall_{i:02d}").contype[0] for i in range(24)) == 24
    cap_mesh = next(asset for asset in assets if asset.get("name") == "cap_shell_visual_mesh")
    assert len(cap_mesh.get("vertex").split()) // 3 == 7 * 96


def test_print_variants_leave_physical_product_unchanged():
    design = MarkerCapDesign()
    baseline = mujoco.MjModel.from_xml_string(make_object_model_xml(design))
    for style in ("plain", "stripe", "checker"):
        model = mujoco.MjModel.from_xml_string(make_object_model_xml(replace(design, label_style=style)))
        for name in ("marker_body", "marker_cap"):
            for attribute in ("mass", "ipos", "inertia"):
                np.testing.assert_array_equal(
                    getattr(model.body(name), attribute), getattr(baseline.body(name), attribute)
                )
        for i in range(baseline.ngeom):
            if baseline.geom_contype[i]:
                old = baseline.geom(i)
                new = model.geom(old.name)
                for attribute in ("size", "pos", "quat", "friction", "solref", "solimp", "condim"):
                    np.testing.assert_array_equal(getattr(old, attribute), getattr(new, attribute))


@pytest.mark.parametrize("seed", [None, 0, 3, 7])
def test_visual_bore_rays_reach_inner_end_without_a_cosmetic_seam_plug(seed):
    design = MarkerCapDesign() if seed is None else sample_design(seed)
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(design))
    data = mujoco.MjData(model)
    data.joint("cap_joint").qpos[:] = [0, 0, 1.5, 1, 0, 0, 0]
    data.joint("marker_joint").qpos[:] = [2, 0, 1.5, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    groups = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    hit = np.empty(1, dtype=np.int32)
    # Keep rays inside triangles rather than exactly on the shared center vertex.
    for fraction in (0.001, 0.3, 0.6):
        distance = mujoco.mj_ray(
            model,
            data,
            np.array([design.bore_radius * fraction, design.bore_radius * 0.037, 1.495]),
            np.array([0.0, 0.0, 1.0]),
            groups,
            True,
            -1,
            hit,
        )
        assert model.geom(hit[0]).name == "cap_shell_visual"
        assert distance == pytest.approx(design.cavity_depth + 0.005, abs=1e-7)
    assets, _ = build_marker_cap(design)
    for name in ("cap_rim_seam_mesh", "cap_end_seam_mesh"):
        mesh = next(asset for asset in assets if asset.get("name") == name)
        vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
        # The inner polygon's apothem bounds every triangle outside the bore.
        assert np.linalg.norm(vertices[:, :2], axis=1).min() * np.cos(np.pi / 96) > design.bore_radius
