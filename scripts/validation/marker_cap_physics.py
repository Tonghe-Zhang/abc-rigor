"""Force-driven MuJoCo marker/cap fixtures and recorded-trajectory rendering.

The Cartesian fixtures are external compliant grips, not a robot policy.
Object qpos is assigned only at initialization. All measured motion thereafter
comes from mj_step. Saved qpos is replayed only when rendering recorded evidence.
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from abc_sim.physics import apply_physics_profile
from abc_sim.randomization.assets.marker_cap import (
    MarkerCapDesign,
    make_object_model_xml,
    sample_design,
)
from abc_sim.task_eval.marker_cap import MarkerCapEvaluator


def world_com_velocity(model, data, body):
    """Return current free-body COM velocity from freshly computed kinematics."""
    address = int(model.jnt_dofadr[model.body_jntadr[body]])
    angular_velocity = data.xmat[body].reshape(3, 3) @ data.qvel[address + 3 : address + 6]
    return data.qvel[address : address + 3] + np.cross(angular_velocity, data.xipos[body] - data.xpos[body])


def material_probe_points(design):
    """Interior sample points; detected overlap is a geometric lower bound."""
    points = []
    radius = design.barrel_radius
    if design.barrel_sides:
        radius *= np.cos(np.pi / design.barrel_sides)
    for z in np.linspace(-(design.marker_length - design.insertion_depth) + 1e-5, -1e-5, 12):
        for r in (0.0, radius * 0.5, radius * 0.999):
            for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                points.append((r * np.cos(angle), r * np.sin(angle), z))
    # The collision frustum has 64 sides. Its inscribed radius keeps samples
    # inside each planar face, including angles between the mesh vertices.
    for z in np.linspace(1e-5, design.nose_length - 1e-5, 12):
        radius = (design.nose_radius + (design.nose_tip_radius - design.nose_radius) * z / design.nose_length) * np.cos(
            np.pi / 64
        )
        for r in (0.0, radius * 0.5, radius * 0.999):
            for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                points.append((r * np.cos(angle), r * np.sin(angle), z))
    for centre in (design.nose_length, design.insertion_depth - design.nib_radius):
        for dz in np.linspace(-0.99, 0.99, 9):
            radius = design.nib_radius * np.sqrt(1 - dz * dz) * 0.999
            for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                points.append((radius * np.cos(angle), radius * np.sin(angle), centre + dz * design.nib_radius))
    return np.array(points)


def sampled_solid_overlap(points_in_cap_frame, design):
    """Measure sampled marker material inside the procedural cap's solid shell."""
    points = points_in_cap_frame
    z = points[:, 2]
    angle = np.arctan2(points[:, 1], points[:, 0])
    sector = np.floor(angle * 24 / (2 * np.pi))
    midpoint = (sector + 0.5) * 2 * np.pi / 24
    projection = points[:, 0] * np.cos(midpoint) + points[:, 1] * np.sin(midpoint)
    inner = design.bore_radius + design.chamfer_width * np.maximum(0, 1 - z / design.chamfer_depth)
    wall = np.minimum.reduce((projection - inner, design.cap_outer_radius - projection, z, design.cavity_depth - z))
    end = np.minimum.reduce(
        (
            design.cap_outer_radius / np.cos(np.pi / 24) - np.linalg.norm(points[:, :2], axis=1),
            z - design.cavity_depth,
            design.cap_length - z,
        )
    )
    return float(max(0.0, wall.max(), end.max()))


@dataclass(frozen=True)
class Case:
    name: str
    mode: str = "aligned"
    force_n: float = 5.0
    timestep_s: float = 0.002
    speed_m_s: float = 0.05
    seed: int | None = None
    lateral_offset_m: float = 0.0
    tilt_deg: float = 0.0
    release: bool = False
    withdraw: bool = False
    physics_profile: str = "round2_low_friction_v1"
    grip_stiffness_nm_rad: float = 0.5
    grip_torque_limit_nm: float = 0.15
    contact_cone_override: str | None = None
    load_hold_s: float = 0.4


def quaternion_y(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])


def rotation(quaternion: np.ndarray) -> np.ndarray:
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quaternion)
    return result.reshape(3, 3)


def initial_site_pose(model, data, body_name, joint_name, site_name, position, quaternion):
    """Place an initial fixture state; never called during measured stepping."""
    assert data.time == 0
    site = model.site(site_name)
    assert site.bodyid == model.body(body_name).id
    address = int(model.joint(joint_name).qposadr[0])
    data.qpos[address : address + 3] = position - rotation(quaternion) @ site.pos
    data.qpos[address + 3 : address + 7] = quaternion


def _warnings(model, data):
    return {
        mujoco.mjtWarning(index).name: int(data.warning[index].number)
        for index in range(len(data.warning))
        if data.warning[index].number
    }


def load_schedule(case: Case, marker_nose: float, *, align_load_duration: bool) -> tuple[float, float, float]:
    approach_duration = (marker_nose + 0.004) / case.speed_m_s + 0.15
    load_boundary = np.ceil(approach_duration * 30.0 - 1e-10) / 30.0
    loaded_end = (load_boundary if align_load_duration else approach_duration) + case.load_hold_s
    final_time = loaded_end + (0.65 if case.withdraw else 0.0) + (1.0 if case.release else 0.0)
    return approach_duration, loaded_end, final_time


def run_case(
    case: Case,
    *,
    keep_trajectory: bool = True,
    align_load_duration: bool = False,
    stop_at_first_failure: bool = False,
) -> dict:
    design = MarkerCapDesign() if case.seed is None else sample_design(case.seed)
    xml = make_object_model_xml(design, timestep=case.timestep_s)
    model = mujoco.MjModel.from_xml_string(xml)
    if case.contact_cone_override is not None:
        model.opt.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC, "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[
            case.contact_cone_override
        ]
    apply_physics_profile(model, case.physics_profile)
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    data = mujoco.MjData(model)
    marker = model.body("marker_body").id
    cap = model.body("marker_cap").id
    bodies = (marker, cap)
    addresses = {body: int(model.jnt_dofadr[model.body_jntadr[body]]) for body in bodies}
    angular_damping = {
        body: 2 * np.sqrt(case.grip_stiffness_nm_rad * float(np.min(model.body_inertia[body]))) for body in bodies
    }
    for body in bodies:
        model.dof_damping[addresses[body] + 3 : addresses[body] + 6] = angular_damping[body]
    body_geom_sets = {body: set(np.flatnonzero(model.geom_bodyid == body).tolist()) for body in bodies}
    geom_names = {geom: model.geom(geom).name for body in bodies for geom in body_geom_sets[body]}
    cap_q = np.array([1.0, 0.0, 0.0, 0.0])
    marker_q = quaternion_y(np.deg2rad(case.tilt_deg))
    table_z = float(model.geom("table_plane").pos[2])
    mouth = np.array([0.0, 0.0, table_z + 0.30])
    gap = 0.002
    drive = np.array([0.0, 0.0, 1.0])
    cap_depth = float(model.site("cap_inner_end").pos[2] - model.site("cap_mouth").pos[2])
    marker_nose = float(model.site("marker_tip").pos[2] - model.site("marker_shoulder").pos[2])
    initial_site = "marker_tip"
    point = mouth - gap * drive + np.array([case.lateral_offset_m, 0.0, 0.0])
    if case.mode == "blind_end":
        marker_q = quaternion_y(np.pi)
        drive = np.array([0.0, 0.0, -1.0])
        point = mouth + np.array([0.0, 0.0, cap_depth + float(design.wall_thickness) + gap])
    elif case.mode == "rear_pen":
        marker_q = quaternion_y(np.pi)
        initial_site = "marker_rear"
    elif case.mode == "sidewall":
        marker_q = quaternion_y(np.pi / 2)
        drive = np.array([1.0, 0.0, 0.0])
        radius = float(design.cap_outer_radius)
        point = mouth + np.array([-radius - gap, 0.0, cap_depth / 2])
    elif case.mode != "aligned":
        raise ValueError(case.mode)
    initial_site_pose(model, data, "marker_cap", "cap_joint", "cap_mouth", mouth, cap_q)
    initial_site_pose(model, data, "marker_body", "marker_joint", initial_site, point, marker_q)
    mujoco.mj_forward(model, data)
    evaluator = MarkerCapEvaluator(model=model, spec=None)
    evaluator.after_reset(model, data)
    material_points = material_probe_points(design)
    original_positions = {body: data.xipos[body].copy() for body in bodies}
    target_rotations = {marker: rotation(marker_q), cap: rotation(cap_q)}
    approach_duration, loaded_end, final_time = load_schedule(
        case, marker_nose, align_load_duration=align_load_duration
    )
    penetration_limit = min(float(design.wall_thickness) * 0.25, float(design.radial_clearance) * 0.5)
    first_failures = {}
    first_failure_qpos = None
    fit_observed = False
    first_fit_time = None
    stop_reason = None
    traces = []
    qpos_frames = []
    frame_times = []
    next_frame = 0.0
    pair_counts = Counter()
    partition_peak = Counter()
    peak_contact_by_pair = {}
    contact_parameters = {}
    max_pair_penetration = 0.0
    peak_contact_qpos = data.qpos.copy()
    peak_contact_time = float(data.time)
    max_global_penetration = 0.0
    minimum_tip_end_margin = float("inf")
    qpos_writes_during_step = 0
    cumulative_fixture_work = 0.0
    start = time.perf_counter()
    nstep = (
        int(np.ceil(final_time / case.timestep_s - 1e-10))
        if align_load_duration
        else round(final_time / case.timestep_s)
    )
    for step in range(nstep):
        # Previous solved contacts were measured at the end of the prior loop.
        # Control must use poses reconstructed from the current integrated qpos.
        mujoco.mj_kinematics(model, data)
        now = float(data.time)
        command_time = np.floor((now + 1e-10) * 30.0) / 30.0
        data.xfrc_applied[:] = 0
        release_at = loaded_end + (0.65 if case.withdraw else 0.0)
        released = case.release and command_time >= release_at
        for body in bodies:
            model.dof_damping[addresses[body] + 3 : addresses[body] + 6] = 0.0 if released else angular_damping[body]
        angular_velocities = {
            body: data.xmat[body].reshape(3, 3) @ data.qvel[addresses[body] + 3 : addresses[body] + 6]
            for body in bodies
        }
        velocities = {body: world_com_velocity(model, data, body) for body in bodies}
        relative_speed = float((velocities[marker] - velocities[cap]) @ drive)
        if command_time < approach_duration:
            axial_force = float(np.clip(5.0 * (case.speed_m_s - relative_speed), -case.force_n, case.force_n))
            phase = "approach"
        elif command_time < loaded_end:
            axial_force = case.force_n
            phase = "sustained_load"
        elif case.withdraw and command_time < loaded_end + 0.65:
            axial_force = float(np.clip(5.0 * (-0.06 - relative_speed), -case.force_n, case.force_n))
            phase = "withdraw"
        else:
            axial_force = 0.0
            phase = "released"
        if not released:
            for body, sign in ((marker, 1.0), (cap, -1.0)):
                mass = model.body_mass[body]
                displacement = data.xipos[body] - original_positions[body]
                transverse = displacement - drive * float(displacement @ drive)
                velocity = velocities[body]
                transverse_velocity = velocity - drive * float(velocity @ drive)
                grip_force = -100.0 * transverse - 2 * np.sqrt(100.0 * mass) * transverse_velocity
                current_rotation = data.xmat[body].reshape(3, 3)
                orientation_error = 0.5 * sum(
                    (np.cross(current_rotation[:, i], target_rotations[body][:, i]) for i in range(3)),
                    np.zeros(3),
                )
                torque = case.grip_stiffness_nm_rad * orientation_error
                torque_length = float(np.linalg.norm(torque))
                if torque_length > case.grip_torque_limit_nm:
                    torque *= case.grip_torque_limit_nm / torque_length
                data.xfrc_applied[body, :3] = -mass * model.opt.gravity + grip_force + sign * axial_force * drive
                data.xfrc_applied[body, 3:] = torque
        fixture_power = sum(float(data.xfrc_applied[body, :3] @ velocities[body]) for body in bodies)
        rotational_power = sum(float(data.xfrc_applied[body, 3:] @ angular_velocities[body]) for body in bodies)
        cumulative_fixture_work += fixture_power * case.timestep_s
        solved_pose_qpos = data.qpos.copy()
        solved_pose_time = float(data.time)
        mujoco.mj_step(model, data)
        evaluator.after_physics_step(model, data)
        score = evaluator.evaluate_model_data(model, data)
        if not all(np.isfinite(array).all() for array in (data.qpos, data.qvel, data.qacc)):
            raise FloatingPointError(f"{case.name}: nonfinite state at step {step}")
        # Forces below must refer to the contacts solved by the preceding mj_step.
        pair_force = 0.0
        pair_penetration = 0.0
        global_penetration = 0.0
        signed_pair_distance = None
        partitions = Counter()
        for index, contact in enumerate(data.contact[: data.ncon]):
            global_penetration = max(global_penetration, -float(contact.dist))
            g1, g2 = int(contact.geom1), int(contact.geom2)
            is_pair = (g1 in body_geom_sets[marker] and g2 in body_geom_sets[cap]) or (
                g2 in body_geom_sets[marker] and g1 in body_geom_sets[cap]
            )
            if not is_pair:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            normal = float(force[0])
            pair_force += normal
            pair_penetration = max(pair_penetration, -float(contact.dist))
            signed_pair_distance = (
                float(contact.dist) if signed_pair_distance is None else min(signed_pair_distance, float(contact.dist))
            )
            names = tuple(sorted((geom_names[g1], geom_names[g2])))
            key = " | ".join(names)
            if key not in contact_parameters:
                contact_parameters[key] = {
                    "friction": contact.friction.tolist(),
                    "solref": contact.solref.tolist(),
                    "solimp": contact.solimp.tolist(),
                    "dimension": int(contact.dim),
                }
            pair_counts[key] += 1
            peak_contact_by_pair[key] = max(peak_contact_by_pair.get(key, 0.0), normal)
            label = "other_pair"
            if any("shoulder" in name or "barrel" in name for name in names):
                label = "shoulder_or_barrel"
            if any("end" in name for name in names):
                label = "blind_end"
            partitions[label] += normal
        for label, force in partitions.items():
            partition_peak[label] = max(partition_peak[label], force)
        if pair_penetration > max_pair_penetration:
            peak_contact_qpos = solved_pose_qpos
            peak_contact_time = solved_pose_time
        max_pair_penetration = max(max_pair_penetration, pair_penetration)
        max_global_penetration = max(max_global_penetration, global_penetration)
        # Kinematics cached by mj_step describe its solved contact configuration.
        cap_axis = data.xmat[cap].reshape(3, 3)[:, 2]
        tip = data.site("marker_tip").xpos
        cap_mouth = data.site("cap_mouth").xpos
        depth = float((tip - cap_mouth) @ cap_axis)
        margin = float((data.site("cap_inner_end").xpos - tip) @ cap_axis)
        tip_local = data.xmat[cap].reshape(3, 3).T @ (tip - cap_mouth)
        probes_world = material_points @ data.xmat[marker].reshape(3, 3).T + data.xpos[marker]
        probes_local = (probes_world - cap_mouth) @ data.xmat[cap].reshape(3, 3)
        overlap = sampled_solid_overlap(probes_local, design)
        axis_cosine = float(data.xmat[marker].reshape(3, 3)[:, 2] @ cap_axis)
        if case.mode == "aligned":
            minimum_tip_end_margin = min(minimum_tip_end_margin, margin)
        energy = data.energy.copy()
        traces.append(
            {
                "time_s": float(data.time),
                "contact_configuration_time_s": solved_pose_time,
                "force_interval_start_s": now,
                "force_interval_end_s": float(data.time),
                "phase": phase,
                "drive_force_n": 0.0 if released else axial_force,
                "relative_drive_speed_m_s": relative_speed,
                "tip_depth_m": depth,
                "tip_end_margin_m": margin,
                "pair_normal_force_sum_n": pair_force,
                "pair_min_signed_contact_distance_m": signed_pair_distance,
                "pair_penetration_m": pair_penetration,
                "global_penetration_m": global_penetration,
                "sampled_material_in_cap_solid_depth_m": overlap,
                "tip_cap_local_x_m": float(tip_local[0]),
                "tip_cap_local_y_m": float(tip_local[1]),
                "axis_cosine": axis_cosine,
                "native_reward": float(score.reward[0]),
                "entry_valid": bool(score.metrics["entry_valid"]),
                "currently_capped": bool(score.metrics["currently_capped"]),
                "seated_once": bool(score.metrics["seated_once"]),
                "grasp_credit": float(score.metrics["grasp_credit"]),
                "placement_credit": float(score.metrics["placement_credit"]),
                "shoulder_barrel_normal_force_n": partitions["shoulder_or_barrel"],
                "blind_end_normal_force_n": partitions["blind_end"],
                "other_pair_normal_force_n": partitions["other_pair"],
                "potential_energy_j": float(energy[0]),
                "kinetic_energy_j": float(energy[1]),
                "fixture_translational_power_w": fixture_power,
                "fixture_rotational_power_w": rotational_power,
                "fixture_total_wrench_power_w": fixture_power + rotational_power,
                "fixture_translational_work_j": cumulative_fixture_work,
                "contact_count": int(data.ncon),
                "constraint_count": int(data.nefc),
                "max_abs_velocity": float(np.max(np.abs(data.qvel))),
                "fixture_active": not released,
            }
        )
        if keep_trajectory and float(data.time) + 1e-10 >= next_frame:
            qpos_frames.append(data.qpos.copy())
            frame_times.append(float(data.time))
            next_frame += 1 / 30
        current_fit = bool(score.metrics["currently_capped"])
        if current_fit and first_fit_time is None:
            first_fit_time = solved_pose_time
        failed_conditions = {
            "pair_penetration_limit": pair_penetration > penetration_limit,
            "sampled_material_overlap_limit": overlap > penetration_limit,
            "lost_confirmed_fit": fit_observed and not current_fit and phase == "sustained_load",
            "loaded_depth_left_0_3mm_seating_band": (
                fit_observed and phase == "sustained_load" and abs(depth - marker_nose) > 0.0003
            ),
            "object_escape_0_2m": any(
                np.linalg.norm(data.xipos[body] - original_positions[body]) > 0.2 for body in bodies
            ),
        }
        for reason, failed in failed_conditions.items():
            if failed and reason not in first_failures:
                if first_failure_qpos is None:
                    first_failure_qpos = solved_pose_qpos.copy()
                first_failures[reason] = {
                    "contact_configuration_time_s": solved_pose_time,
                    "step_end_time_s": float(data.time),
                    "trace_index": len(traces) - 1,
                }
        fit_observed |= current_fit
        if stop_at_first_failure and any(failed_conditions.values()):
            stop_reason = [reason for reason, failed in failed_conditions.items() if failed]
            if keep_trajectory and frame_times[-1] != float(data.time):
                qpos_frames.append(data.qpos.copy())
                frame_times.append(float(data.time))
            break
    wall_seconds = time.perf_counter() - start
    loaded = [row for row in traces if row["phase"] == "sustained_load"]
    steady = [row for row in loaded if row["force_interval_start_s"] >= loaded[0]["force_interval_start_s"] + 0.1]
    actual_loaded_seconds = len(loaded) * case.timestep_s
    summary = {
        "controller_force_application_point": "inertial COM",
        "controller_feedback_point": "inertial COM",
        "velocity_convention": (
            "world COM velocity = free-joint origin velocity + world angular velocity cross COM offset"
        ),
        "case": asdict(case),
        "design": asdict(design),
        "physics_backend": "MuJoCo CPU mj_step",
        "mujoco_version": mujoco.__version__,
        "simulation_seconds": float(data.time),
        "steps": len(traces),
        "planned_steps": nstep,
        "terminated_early": len(traces) < nstep,
        "stop_reason": stop_reason,
        "first_failure_events": first_failures,
        "physics_bound_violations": [
            reason
            for reason in first_failures
            if reason in ("pair_penetration_limit", "sampled_material_overlap_limit")
        ],
        "alignment_events": [
            reason
            for reason in first_failures
            if reason in ("lost_confirmed_fit", "loaded_depth_left_0_3mm_seating_band", "object_escape_0_2m")
        ],
        "outcome_interpretation": (
            "Loss of fit or sideways escape under compliant COM supports is an alignment outcome, "
            "not by itself a physics defect. Early-stop prefixes do not establish a completed load hold."
        ),
        "first_confirmed_fit_time_s": first_fit_time,
        "load_duration_boundary_aligned": align_load_duration,
        "actual_loaded_seconds": actual_loaded_seconds,
        "loaded_interval_start_s": loaded[0]["force_interval_start_s"] if loaded else None,
        "loaded_interval_end_s": loaded[-1]["force_interval_end_s"] if loaded else None,
        "requested_loaded_seconds_completed": actual_loaded_seconds + 1e-10 >= case.load_hold_s,
        "force_measurement_scope": (
            "drive_force_n is the commanded balanced COM wrench on each object; "
            "pair_normal_force_sum_n sums solved normal magnitudes across marker/cap contacts, not axial force."
        ),
        "wall_seconds": wall_seconds,
        "microseconds_per_step": wall_seconds * 1e6 / len(traces),
        "model_timestep_s": float(model.opt.timestep),
        "solver_iterations": int(model.opt.iterations),
        "physics_profile": case.physics_profile,
        "drive_command_clock_hz": 30.0,
        "compliant_grip_feedback_clock": "every physics tick; external fixture, not robot policy",
        "control_pose_freshness": "mj_kinematics from current integrated qpos before each wrench",
        "fixture_angular_damping_nm_s": {model.body(body).name: value for body, value in angular_damping.items()},
        "fixture_angular_damping_integration": "MuJoCo implicit joint damping, removed on release",
        "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
        "solver": mujoco.mjtSolver(int(model.opt.solver)).name,
        "cone": mujoco.mjtCone(int(model.opt.cone)).name,
        "solver_tolerance": float(model.opt.tolerance),
        "contact_parameters": contact_parameters,
        "marker_mass_kg": float(model.body_mass[marker]),
        "cap_mass_kg": float(model.body_mass[cap]),
        "insertion_length_m": marker_nose,
        "cap_internal_depth_m": cap_depth,
        "nominal_seated_tip_end_margin_m": cap_depth - marker_nose,
        "max_pair_penetration_m": max_pair_penetration,
        "max_global_penetration_m": max_global_penetration,
        "max_sampled_material_overlap_m": max(row["sampled_material_in_cap_solid_depth_m"] for row in traces),
        "material_probe_scope": (
            "Interior material samples in actual cap frame; positive overlap proves sampled solid penetration, "
            "zero does not prove absence."
        ),
        "loaded_tip_cap_local_x_range_m": [
            min(row["tip_cap_local_x_m"] for row in loaded),
            max(row["tip_cap_local_x_m"] for row in loaded),
        ]
        if loaded
        else None,
        "loaded_axis_cosine_range": [
            min(row["axis_cosine"] for row in loaded),
            max(row["axis_cosine"] for row in loaded),
        ]
        if loaded
        else None,
        "engineering_pair_penetration_limit_m": penetration_limit,
        "within_pair_penetration_limit": max_pair_penetration <= penetration_limit,
        "steady_peak_pair_penetration_m": max(row["pair_penetration_m"] for row in steady) if steady else None,
        "steady_median_pair_penetration_m": float(np.median([row["pair_penetration_m"] for row in steady]))
        if steady
        else None,
        "steady_pair_penetration_fraction_of_wall": max(row["pair_penetration_m"] for row in steady)
        / float(design.wall_thickness)
        if steady
        else None,
        "steady_pair_penetration_fraction_of_clearance": max(row["pair_penetration_m"] for row in steady)
        / float(design.radial_clearance)
        if steady
        else None,
        "minimum_tip_end_margin_m": minimum_tip_end_margin if case.mode == "aligned" else None,
        "loaded_tip_depth_range_m": [
            min(row["tip_depth_m"] for row in loaded),
            max(row["tip_depth_m"] for row in loaded),
        ]
        if loaded
        else None,
        "loaded_peak_blind_end_normal_force_n": max(row["blind_end_normal_force_n"] for row in loaded)
        if loaded
        else None,
        "peak_pair_normal_force_sum_n": max(row["pair_normal_force_sum_n"] for row in traces),
        "peak_kinetic_energy_j": max(row["kinetic_energy_j"] for row in traces),
        "max_contact_count": max(row["contact_count"] for row in traces),
        "warnings": _warnings(model, data),
        "finite": True,
        "qpos_writes_during_measured_stepping": qpos_writes_during_step,
        "contact_pair_occurrences": dict(pair_counts),
        "peak_normal_force_by_pair": peak_contact_by_pair,
        "peak_normal_force_partition": dict(partition_peak),
        "final_tip_depth_m": traces[-1]["tip_depth_m"],
        "final_kinetic_energy_j": traces[-1]["kinetic_energy_j"],
        "native_reward_peak": max(row["native_reward"] for row in traces),
        "native_reward_final": traces[-1]["native_reward"],
        "native_seated_observed": any(row["seated_once"] for row in traces),
        "native_grasp_credit_peak": max(row["grasp_credit"] for row in traces),
        "native_placement_credit_peak": max(row["placement_credit"] for row in traces),
        "native_reward_events": score.metrics["reward_event_log"],
        "native_reward_version": score.metrics["reward_version"],
        "native_reward_event_times": score.metrics["reward_events"],
        "fixture": (
            "Balanced axial drive plus 100 N/m transverse COM grips and capped angular grips with "
            "implicit viscous damping and gravity compensation; all grips removed during release."
        ),
        "peak_contact_configuration_time_s": peak_contact_time,
        "robot_policy_qualification": False,
    }
    return {
        "summary": summary,
        "trace": traces,
        "xml": xml,
        "qpos": np.array(qpos_frames),
        "frame_times": np.array(frame_times),
        "peak_contact_qpos": peak_contact_qpos,
        "first_failure_qpos": first_failure_qpos,
    }


def render_case(result, output: Path, *, collision: bool):
    import imageio.v2 as imageio

    tree = ET.fromstring(result["xml"])
    ET.SubElement(
        tree.find("asset"),
        "texture",
        name="report_sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.8 0.85 0.9",
        rgb2="0.96 0.97 0.98",
        width="128",
        height="768",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    model.vis.headlight.ambient[:] = 0.5
    model.vis.headlight.diffuse[:] = 0.8
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, float(model.geom("table_plane").pos[2]) + 0.25]
    camera.distance = 0.43
    camera.azimuth = 120
    camera.elevation = -15
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1
    option.geomgroup[3 if collision else 2] = 1
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        with imageio.get_writer(output, fps=30, codec="libx264", quality=8) as writer:
            for qpos in result["qpos"]:
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                positions = np.array([data.xpos[model.body(name).id] for name in ("marker_body", "marker_cap")])
                camera.lookat[:] = positions.mean(axis=0)
                camera.distance = max(0.43, float(np.linalg.norm(positions[1] - positions[0])) * 1.6 + 0.25)
                renderer.update_scene(data, camera=camera, scene_option=option)
                writer.append_data(renderer.render())


def cases_for_suite(suite: str):
    cases = [
        Case("nominal_5n"),
        Case("nominal_10n", force_n=10),
        Case("nominal_20n", force_n=20),
        Case("stress_50n", force_n=50),
        Case("skew_8deg_10n", force_n=10, tilt_deg=8),
        Case("jam_offset_10n", force_n=10, lateral_offset_m=0.004),
        Case("blind_end_10n", mode="blind_end", force_n=10),
        Case("sidewall_10n", mode="sidewall", force_n=10),
        Case("rear_pen_10n", mode="rear_pen", force_n=10),
        Case("withdraw_5n", withdraw=True),
        Case("drop_after_seating_5n", release=True),
    ]
    if suite == "full":
        for dt in (0.001, 0.0005):
            for force in (5, 10, 20, 50):
                cases.append(Case(f"aligned_{force}n_dt{dt}", force_n=force, timestep_s=dt))
        for speed in (0.01, 0.1, 0.5):
            cases.append(Case(f"speed_{speed}_10n", force_n=10, speed_m_s=speed))
        for seed in range(8):
            cases.append(Case(f"variant_{seed}_10n", force_n=10, seed=seed))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("quick", "full"), default="quick")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for case in cases_for_suite(args.suite):
        result = run_case(case)
        directory = args.output / case.name
        directory.mkdir(exist_ok=False)
        (directory / "scene.xml").write_text(result["xml"])
        (directory / "summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
        (directory / "trace.json").write_text(json.dumps(result["trace"]) + "\n")
        np.savez_compressed(directory / "trajectory.npz", qpos=result["qpos"], time=result["frame_times"])
        if args.render and case.name in ("nominal_10n", "skew_8deg_10n", "blind_end_10n", "drop_after_seating_5n"):
            for collision in (False, True):
                render_case(result, directory / ("collision.mp4" if collision else "visual.mp4"), collision=collision)
        summaries.append(result["summary"])
        print(
            json.dumps(
                {
                    key: result["summary"][key]
                    for key in (
                        "case",
                        "max_pair_penetration_m",
                        "within_pair_penetration_limit",
                        "warnings",
                        "microseconds_per_step",
                    )
                }
            ),
            flush=True,
        )
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
