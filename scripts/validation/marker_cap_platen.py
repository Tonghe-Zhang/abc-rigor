"""Compress a free seated marker/cap through visible flat fixture contacts.

The lower barrel has a clearance guide; the platen has one vertical slide joint.
Neither object is attached, pose-controlled or given artificial retention.
This is a compression specimen, not insertion, native-gripper or policy success.
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from abc_sim.randomization.assets.marker_cap import MarkerCapDesign, build_marker_cap


@dataclass(frozen=True)
class PlatenCase:
    name: str
    force_n: float = 20.0
    timestep_s: float = 0.002
    hold_s: float = 5.0
    tilt_deg: float = 0.0
    offset_m: float = 0.0
    guide_clearance_m: float = 0.0005

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())[1:]).all():
            raise ValueError("Fixture parameters must be finite.")
        if min(self.force_n, self.timestep_s, self.hold_s, self.guide_clearance_m) <= 0:
            raise ValueError("Force, timestep, hold and guide clearance must be positive.")


def build_scene(case: PlatenCase) -> str:
    design = MarkerCapDesign()
    assets, bodies = build_marker_cap(design)
    root = ET.Element("mujoco", model="marker_cap_contact_platen")
    ET.SubElement(root, "compiler", angle="radian")
    option = ET.SubElement(
        root,
        "option",
        timestep=str(case.timestep_s),
        integrator="implicitfast",
        solver="Newton",
        iterations="100",
        tolerance="1e-10",
        cone="pyramidal",
    )
    ET.SubElement(option, "flag", energy="enable", fwdinv="enable")
    ET.SubElement(root, "asset").extend(assets)
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -0.5 0.6", dir="0 0 -1")
    contact = dict(friction="0.7 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.0005", condim="4")
    ET.SubElement(
        world,
        "geom",
        name="flat_base",
        type="box",
        pos="0 0 -0.005",
        size="0.04 0.04 0.005",
        rgba="0.35 0.4 0.45 1",
        **contact,
    )
    shoulder_z = design.marker_length - design.insertion_depth
    marker, cap = bodies
    marker.set("pos", f"0 0 {shoulder_z}")
    marker.set("quat", "1 0 0 0")
    tilt = np.deg2rad(case.tilt_deg)
    # Lift the tilted mouth so its lowest rim starts above the shoulder.
    cap_z = shoulder_z + design.cap_outer_radius * abs(np.sin(tilt)) + 0.00005
    cap.set("pos", f"{case.offset_m} 0 {cap_z}")
    cap.set("quat", f"{np.cos(tilt / 2)} 0 {np.sin(tilt / 2)} 0")
    world.extend(bodies)
    # Two open square guide bands contact only the lower barrel. Their clearance
    # is explicit and their colliders are visible; the cap is never retained.
    half_gap = design.barrel_radius + case.guide_clearance_m
    for level, z in enumerate((0.025, 0.095)):
        for axis in range(2):
            for sign in (-1, 1):
                pos = [0.0, 0.0, z]
                size = [0.02, 0.02, 0.005]
                pos[axis] = sign * (half_gap + 0.004)
                size[axis] = 0.004
                ET.SubElement(
                    world,
                    "geom",
                    name=f"barrel_guide_{level}_{axis}_{sign}",
                    type="box",
                    pos=" ".join(map(str, pos)),
                    size=" ".join(map(str, size)),
                    rgba="0.8 0.5 0.15 1",
                    **contact,
                )
    cap_highest = cap_z + design.cap_length * np.cos(tilt) + design.cap_outer_radius * abs(np.sin(tilt))
    platen = ET.SubElement(
        world,
        "body",
        name="platen",
        pos=f"0 0 {cap_highest + 0.0051}",
        gravcomp="1",
    )
    ET.SubElement(platen, "joint", name="platen_slide", type="slide", axis="0 0 1", damping="2")
    ET.SubElement(
        platen,
        "geom",
        name="flat_platen",
        type="box",
        size="0.04 0.04 0.005",
        mass="0.1",
        rgba="0.4 0.55 0.65 1",
        **contact,
    )
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(
        actuator,
        "motor",
        name="compression",
        joint="platen_slide",
        gear="1",
        ctrllimited="true",
        ctrlrange=f"{-case.force_n} {case.force_n}",
    )
    return ET.tostring(root, encoding="unicode")


def contact_measurements(model, data, marker, cap, platen):
    """Return signed world-z forces on the compressed bodies at solved contacts."""
    forces = dict(platen_cap=0.0, marker_cap=0.0, base_marker=0.0, guide_marker=0.0)
    overlaps = dict(pair=0.0, platen_cap=0.0, base_marker=0.0, guide_marker=0.0, other=0.0)
    contacts = []
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact[: data.ncon]):
        geoms = [int(contact.geom1), int(contact.geom2)]
        owners = [int(model.geom_bodyid[g]) for g in geoms]
        names = [model.geom(g).name for g in geoms]
        mujoco.mj_contactForce(model, data, index, wrench)
        world_force = contact.frame.reshape(3, 3).T @ wrench[:3]
        category, recipient, compression_sign = "other", None, 1
        if set(owners) == {marker, cap}:
            category, recipient = "pair", cap
        elif set(owners) == {platen, cap}:
            category, recipient, compression_sign = "platen_cap", cap, -1
        elif marker in owners and "flat_base" in names:
            category, recipient = "base_marker", marker
        elif marker in owners and any(name.startswith("barrel_guide_") for name in names):
            category, recipient = "guide_marker", marker
        penetration = max(0.0, -float(contact.dist))
        overlaps[category] = max(overlaps[category], penetration)
        if recipient is not None:
            signed_z = float(world_force[2]) * (1 if owners[1] == recipient else -1)
            forces["marker_cap" if category == "pair" else category] += compression_sign * signed_z
        contacts.append({"geoms": names, "normal_force_n": float(wrench[0]), "penetration_m": penetration})
    return forces, overlaps, contacts


def classify_row(row, *, penetration_limit_m, force_n):
    """Keep alignment outcomes separate from physical bounds and safety stops."""
    physical = [f"{name}_penetration" for name, value in row["penetration_m"].items() if value > penetration_limit_m]
    safety = []
    if row["kinetic_energy_j"] > 10:
        safety.append("kinetic_energy_above_10j")
    if max(abs(value) for value in row["force_n"].values()) > max(1000, 50 * force_n):
        safety.append("contact_force_safety_bound")
    if max((c["normal_force_n"] for c in row["contacts"]), default=0.0) > max(1000, 50 * force_n):
        safety.append("individual_contact_force_safety_bound")
    alignment = []
    if row["tip_radial_m"] > 0.0012 or row["axis_tilt_deg"] > 5:
        alignment.append("alignment_departure")
    if abs(row["tip_depth_m"] - 0.026) > 0.0006:
        alignment.append("seating_depth_departure")
    return physical, safety, alignment


def run_case(case: PlatenCase):
    xml = build_scene(case)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    marker, cap, platen = [model.body(name).id for name in ("marker_body", "marker_cap", "platen")]
    mujoco.mj_forward(model, data)
    design = MarkerCapDesign()
    limit = min(design.wall_thickness / 4, design.radial_clearance / 2)
    settle_s, ramp_s = 0.3, 0.5
    hold_start = settle_s + ramp_s
    steps = int(np.ceil((hold_start + case.hold_s) / case.timestep_s - 1e-10))
    trace, frames, frame_times = [], [], []
    first_physical, first_alignment, first_safety = {}, {}, {}
    longest_loaded = current_loaded = 0.0
    commanded_hold = 0.0
    stop_reason = None
    start = time.perf_counter()
    previous_energy = float(data.energy.sum())
    actuator_work = damping_work = 0.0
    slider = int(model.joint("platen_slide").dofadr[0])
    for step in range(steps):
        before = float(data.time)
        preload = min(0.2, case.force_n)
        command = (
            preload
            if before < settle_s
            else min(case.force_n, preload + (case.force_n - preload) * (before - settle_s) / ramp_s)
        )
        phase = "hold" if before + 1e-10 >= hold_start else ("settle" if before < settle_s else "ramp")
        data.ctrl[0] = -command
        velocity = float(data.qvel[slider])
        actuator_work += -command * velocity * case.timestep_s
        damping_work += -2 * velocity**2 * case.timestep_s
        solved_qpos = data.qpos.copy()
        mujoco.mj_step(model, data)
        if not all(np.isfinite(value).all() for value in (data.qpos, data.qvel, data.qacc, data.energy)):
            stop_reason = "nonfinite_dynamics"
            break
        if not np.isclose(data.time - before, case.timestep_s, rtol=1e-7, atol=1e-12):
            stop_reason = "physics_clock_reset"
            break
        forces, overlaps, contacts = contact_measurements(model, data, marker, cap, platen)
        rotation = data.xmat[cap].reshape(3, 3)
        local = (data.site("marker_tip").xpos - data.site("cap_mouth").xpos) @ rotation
        cosine = float(data.xmat[marker].reshape(3, 3)[:, 2] @ rotation[:, 2])
        total_energy = float(data.energy.sum())
        row = {
            "time_s": float(data.time),
            "contact_configuration_time_s": before,
            "phase": phase,
            "commanded_force_n": command,
            "force_n": forces,
            "penetration_m": overlaps,
            "tip_depth_m": float(local[2]),
            "tip_radial_m": float(np.linalg.norm(local[:2])),
            "axis_tilt_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
            "platen_position_m": float(data.xpos[platen, 2]),
            "platen_velocity_m_s": float(data.qvel[slider]),
            "kinetic_energy_j": float(data.energy[1]),
            "potential_energy_j": float(data.energy[0]),
            "energy_change_j": total_energy - previous_energy,
            "actuator_work_j": actuator_work,
            "platen_damping_work_j": damping_work,
            "solver_iterations": data.solver_niter.tolist(),
            "solver_fwdinv": data.solver_fwdinv.tolist(),
            "contacts": contacts,
        }
        previous_energy = total_energy
        trace.append(row)
        physical, safety, alignment = classify_row(row, penetration_limit_m=limit, force_n=case.force_n)
        for observed, reasons in ((first_physical, physical), (first_safety, safety), (first_alignment, alignment)):
            for reason in reasons:
                if reason not in observed:
                    observed[reason] = {"contact_configuration_time_s": before, "trace_index": len(trace) - 1}
        loaded = phase == "hold" and all(
            0.95 * case.force_n <= forces[key] <= 1.05 * case.force_n + (design.marker_mass + design.cap_mass) * 9.81
            for key in ("platen_cap", "marker_cap", "base_marker")
        )
        commanded_hold += case.timestep_s if phase == "hold" else 0.0
        current_loaded = current_loaded + case.timestep_s if loaded else 0.0
        longest_loaded = max(longest_loaded, current_loaded)
        row["all_three_interfaces_at_target_load"] = loaded
        if step % max(1, round(1 / (30 * case.timestep_s))) == 0 or physical or safety or step == steps - 1:
            frames.append(solved_qpos)
            frame_times.append(before)
        if physical or safety:
            stop_reason = physical + safety
            break
    if not trace:
        raise RuntimeError(f"No finite solved-contact rows: {stop_reason}")
    warnings = {str(i): int(w.number) for i, w in enumerate(data.warning) if w.number}
    hold = [r for r in trace if r["phase"] == "hold"]
    summary = {
        "case": asdict(case),
        "scope": "Initially seated specimen compression through flat contacts.",
        "mujoco_version": mujoco.__version__,
        "wall_seconds": time.perf_counter() - start,
        "simulation_seconds": float(data.time),
        "steps": len(trace),
        "planned_steps": steps,
        "stop_reason": stop_reason,
        "physics_bound_violations": first_physical,
        "safety_stops": first_safety,
        "alignment_events": first_alignment,
        "penetration_limit_m": limit,
        "commanded_target_hold_seconds": commanded_hold,
        "longest_continuous_measured_target_load_seconds": longest_loaded,
        "measured_load_definition": (
            "All three interfaces at 95%-105% of target, allowing specimen gravity in upper bound."
        ),
        "requested_hold_completed": commanded_hold + case.timestep_s / 2 >= case.hold_s,
        "compression_qualified": (
            longest_loaded + case.timestep_s / 2 >= case.hold_s
            and not first_physical
            and not first_safety
            and not warnings
            and stop_reason is None
        ),
        "peak_penetration_m": {k: max(r["penetration_m"][k] for r in trace) for k in trace[0]["penetration_m"]},
        "hold_force_median_n": {k: float(np.median([r["force_n"][k] for r in hold])) for k in trace[0]["force_n"]}
        if hold
        else None,
        "peak_kinetic_energy_j": max(r["kinetic_energy_j"] for r in trace),
        "warnings": warnings,
        "finite": stop_reason != "nonfinite_dynamics",
        "object_pose_writes_after_initialization": 0,
        "external_object_wrenches": 0,
        "object_mass_kg": {model.body(b).name: float(model.body_mass[b]) for b in (marker, cap)},
        "object_inertia_kg_m2": {model.body(b).name: model.body_inertia[b].tolist() for b in (marker, cap)},
        "gravity": {
            "platen_mass_kg": float(model.body_mass[platen]),
            "platen_gravity_compensation": float(model.body_gravcomp[platen]),
            "cap_weight_n": float(-model.opt.gravity[2] * model.body_mass[cap]),
            "specimen_weight_n": float(-model.opt.gravity[2] * (model.body_mass[marker] + model.body_mass[cap])),
            "load_path": (
                "Platen contact excludes compensated platen weight; shoulder adds cap weight; "
                "base adds specimen weight."
            ),
        },
        "fixture": (
            "80 mm flat platen on z slide, fixed 80 mm flat base, two visible lower-barrel clearance guide bands."
        ),
        "fixture_only_actuation": True,
        "initially_seated": True,
        "insertion_or_native_grasp_qualified": False,
        "energy_scope": (
            "Energy and actuator/damping work are diagnostics; contact dissipation is not an energy residual."
        ),
        "solver": "Newton",
        "integrator": "implicitfast",
        "cone": "pyramidal",
        "solver_iterations_limit": int(model.opt.iterations),
        "solver_tolerance": float(model.opt.tolerance),
    }
    return {"summary": summary, "trace": trace, "xml": xml, "qpos": np.array(frames), "time": np.array(frame_times)}


def summarize_native_grasp(trace, *, target_force_n, timestep_s):
    """Assess measured native-finger contact and load without inferring capacity."""
    eligible = {"lift", "lifted_hold", "insert", "loaded_hold"}
    longest = current = 0.0
    first_slip = None
    first_contact_loss = None
    loss_duration = 0.0
    lost_fit_under_grasp = []
    previously_capped = False
    for row in trace:
        four_contacts = min(row["finger_normal_force_n"].values()) >= 0.05
        slip = max(row["fixed_material_grasp_point_slip_m"]) > 0.002
        measured_loaded = 0.95 * target_force_n <= row["pair_axial_load_n"] <= 1.05 * target_force_n
        if row["phase"] in eligible:
            if slip and first_slip is None:
                first_slip = row["time_s"]
            loss_duration = 0.0 if four_contacts else loss_duration + timestep_s
            if loss_duration + 1e-10 >= 0.05 and first_contact_loss is None:
                first_contact_loss = row["time_s"] - loss_duration + timestep_s
        maintained_grasp = four_contacts and not slip
        if previously_capped and not row["currently_capped"] and maintained_grasp and measured_loaded:
            lost_fit_under_grasp.append(row["time_s"])
        valid = (
            row["phase"] in ("insert", "loaded_hold")
            and maintained_grasp
            and measured_loaded
            and row["currently_capped"]
        )
        current = current + timestep_s if valid else 0.0
        longest = max(longest, current)
        previously_capped = row["currently_capped"]
    onsets = [t for t in (first_slip, first_contact_loss) if t is not None]
    onset = min(onsets) if onsets else None
    phases = {}
    for name in ("grip_hold", "lift", "lifted_hold", "insert", "loaded_hold"):
        rows = [r for r in trace if r["phase"] == name]
        phases[name] = {
            "recorded_seconds": len(rows) * timestep_s,
            "median_finger_contact_n": {
                key: float(np.median([r["finger_normal_force_n"][key] for r in rows]))
                for key in trace[0]["finger_normal_force_n"]
            }
            if rows
            else None,
            "peak_axial_load_n": max((r["pair_axial_load_n"] for r in rows), default=0.0),
            "seconds_at_target_load": sum(
                0.95 * target_force_n <= r["pair_axial_load_n"] <= 1.05 * target_force_n for r in rows
            )
            * timestep_s,
        }
    prefixes = {}
    for label, rows in (
        ("before_grip_loss", [r for r in trace if onset is None or r["time_s"] < onset]),
        ("after_grip_loss", [r for r in trace if onset is not None and r["time_s"] >= onset]),
    ):
        prefixes[label] = {
            "recorded_seconds": len(rows) * timestep_s,
            "peak_penetration_m": {
                key: max((r["penetration_m"][key] for r in rows), default=0.0) for key in trace[0]["penetration_m"]
            },
            "peak_axial_load_n": max((r["pair_axial_load_n"] for r in rows), default=0.0),
        }
    return {
        "target_force_n": target_force_n,
        "force_scope": "Target is the palm servo force limit; reported interface force is measured separately.",
        "first_material_point_slip_above_2mm_s": first_slip,
        "first_sustained_finger_contact_loss_s": first_contact_loss,
        "grip_loss_partition_time_s": onset,
        "longest_continuous_actual_load_with_grasp_and_fit_s": longest,
        "lost_fit_while_loaded_and_grasp_maintained_times_s": lost_fit_under_grasp,
        "phases": phases,
        "penetration_prefixes": prefixes,
        "interpretation": (
            "Loss of grasp or fit alone is a holding/manipulation limitation. Excessive overlap remains "
            "a separate bound failure. Lost fit under measured load and maintained bilateral grasp "
            "is an event requiring investigation, not proof of a solver defect."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", type=float, default=20)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--hold", type=float, default=5)
    parser.add_argument("--tilt", type=float, default=0)
    parser.add_argument("--offset", type=float, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = run_case(PlatenCase(args.output.name, args.force, args.dt, args.hold, args.tilt, args.offset))
    for name in ("summary", "trace"):
        (args.output / f"{name}.json").write_text(json.dumps(result[name], indent=2, allow_nan=False) + "\n")
    (args.output / "scene.xml").write_text(result["xml"])
    np.savez_compressed(args.output / "trajectory.npz", qpos=result["qpos"], time=result["time"])
    print(json.dumps(result["summary"], allow_nan=False))


if __name__ == "__main__":
    main()
