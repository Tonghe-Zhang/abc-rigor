"""Yaw-aware target placement with bounded collision geometry and no simulator execution."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def corners(rect, x, y, yaw):
    left, right, bottom, top = rect
    points = np.array([[left, bottom], [right, bottom], [right, top], [left, top]])
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + [x, y]


def placed_quad(scene, obj, xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return scene.cls._object_footprint(obj) @ np.array([[c, s], [-s, c]]) + xy


def contains(quad, points):
    edges = np.roll(quad, -1, axis=0) - quad
    normals = np.column_stack([-edges[:, 1], edges[:, 0]])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    bounds, projected = quad @ normals.T, points @ normals.T
    return np.all((projected >= bounds.min(0) - 1e-12) & (projected <= bounds.max(0) + 1e-12))


def overlap(first, second, margin):
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        normals = np.column_stack([-edges[:, 1], edges[:, 0]])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        a, b = first @ normals.T, second @ normals.T
        if np.any((a.max(0) + margin <= b.min(0)) | (b.max(0) + margin <= a.min(0))):
            return False
    return True


class Draws:
    def __init__(self, poses):
        self.values = iter(value for pose in poses for value in pose)

    def uniform(self, low, high):
        value = next(self.values)
        assert low <= value <= high
        return value


@pytest.fixture
def scene(monkeypatch, tmp_path):
    # Only the asset geometry interfaces are needed; class construction never builds a model.
    namespace = SimpleNamespace(
        BE=SimpleNamespace(),
        ARM_BASES=((0.2525, 0.31), (0.2525, -0.31)),
        _corners=corners,
        _overlap=overlap,
    )

    def q2m(q):
        w, x, y, z = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    for name, module in {
        "bread_env_v3": namespace,
        "bread_env_v4": SimpleNamespace(),
        "bread_reward": SimpleNamespace(BreadTongsEvaluator=object),
        "bread_tasks": SimpleNamespace(BreadTask=object),
        "pick_env": SimpleNamespace(PickEnv=object, col_points=lambda obj: obj["collision_points"], q2m=q2m),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "plugins/abc_tongs_tasks/recep.py"
    spec = importlib.util.spec_from_file_location("_test_tongs_placement", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.classes()[0]
    monkeypatch.setitem(module.OBJ_REGION, "restarts", 1)
    monkeypatch.setitem(module.OBJ_REGION, "tries", 2)

    def info(name, half=(0.09, 0.02), center=(0.0, 0.0), rest_yaw=0.0, rest_quat=None):
        vertices = corners((-half[0], half[0], -half[1], half[1]), *center, 0)
        points = np.concatenate([np.column_stack([vertices, np.full(4, z)]) for z in (-0.01, 0.01)])
        quat = [np.cos(rest_yaw / 2), 0, 0, np.sin(rest_yaw / 2)] if rest_quat is None else rest_quat
        path = tmp_path / f"{name}.npz"
        np.savez(path, collision_points=points, rest_quat=quat)
        resting = points @ q2m(quat).T
        c_xy = (resting[:, :2].min(0) + resting[:, :2].max(0)) / 2
        return dict(name=name, path=path, c_xy=c_xy, r_xy=float(np.linalg.norm(resting[:, :2] - c_xy, axis=1).max()))

    def sampler(targets, poses, distractors=()):
        env = cls.__new__(cls)
        env._tpool, env._dpool = list(targets), list(distractors)
        env._RR = {"poses": Draws(poses) if isinstance(poses, list) else poses}
        env.n_dis = len(distractors)
        return env

    return SimpleNamespace(module=module, cls=cls, info=info, sampler=sampler, q2m=q2m)


def channel():
    return [
        (corners((-0.5, 0.5, 0.06, 0.5), 0.7, 0, 0), 0.03),
        (corners((-0.5, 0.5, -0.5, -0.06), 0.7, 0, 0), 0.03),
    ]


@pytest.mark.parametrize("dest", ["bag", "tray", "bowl"])
@pytest.mark.parametrize("n_targets", [1, 2, 3])
def test_target_and_distractor_pools_exclude_bread(scene, monkeypatch, dest, n_targets):
    catalogue = [
        {"name": name}
        for name in (
            "croissant",
            "bun",
            "yellow_block",
            "blue_cube",
            "orange",
            "mango",
            "toy_car",
            "paint_jar",
            "glass_jar",
            "scrub_brush",
            "screwdriver",
        )
    ]
    monkeypatch.setattr(sys.modules["pick_env"], "catalogue", lambda: catalogue, raising=False)

    def receptacle(env):
        env.rec = {"kind": env.dest}

    class PackBuilder:
        def __init__(self, **kwargs):
            self.params = {"breads": [{"label": "bread"} for _ in range(kwargs["n_breads"])]}
            objects = self._tpool + self._dpool[: self.n_dis]
            self.pp_objects = [(f"pp_o{i}", obj, ()) for i, obj in enumerate(objects)]
            self._layout_attempts = 1

    monkeypatch.setattr(sys.modules["bread_tasks"], "BreadPlaceEnv", PackBuilder, raising=False)
    monkeypatch.setattr(scene.cls, "_rec_params", receptacle)
    for seed in range(16):
        env = scene.cls(seed=seed, dest=dest, n_targets=n_targets, bowl_dir="unused-by-builder")
        params = env.params["pick_place"]
        assert params["n_breads"] == 0
        assert env.params["breads"] == []
        assert len(params["targets"]) == n_targets
        assert all(target["kind"] == "object" for target in params["targets"])
        assert 2 <= len(params["distractors"]) <= 4
        objects = params["targets"] + params["distractors"]
        classes = [scene.module.obj_class(obj["name"]) for obj in objects]
        assert "bread" not in classes
        assert len(set(classes)) == len(classes)


def test_collision_bounds_use_recorded_rest_orientation_and_footprint_center(scene):
    obj = scene.info("offset_rotated", center=(0.2, -0.3), rest_yaw=np.pi / 2)
    quad = scene.cls._object_footprint(obj)
    np.testing.assert_allclose(quad.min(0), (-0.02, -0.09), atol=1e-12)
    np.testing.assert_allclose(quad.max(0), (0.02, 0.09), atol=1e-12)


def test_non_yaw_rest_quaternion_projects_height_and_preserves_offset(scene):
    quat = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    obj = scene.info("tilted", center=(0.2, -0.3), rest_quat=quat)
    quad = scene.cls._object_footprint(obj)
    np.testing.assert_allclose(quad.min(0), (-0.09, -0.01), atol=1e-12)
    np.testing.assert_allclose(quad.max(0), (0.09, 0.01), atol=1e-12)
    with np.load(obj["path"]) as recorded:
        points = recorded["collision_points"] @ scene.q2m(quat).T
    assert contains(quad, points[:, :2] - obj["c_xy"])


def test_diagonal_collision_footprint_remains_enclosed_without_axis_aligned_inflation(scene):
    obj = scene.info("diagonal", center=(0.2, -0.3), rest_yaw=np.deg2rad(40))
    quad = scene.cls._object_footprint(obj)
    edges = np.roll(quad, -1, axis=0) - quad
    np.testing.assert_allclose(sorted(np.linalg.norm(edges, axis=1)), [0.04, 0.04, 0.18, 0.18], atol=1e-12)
    with np.load(obj["path"]) as recorded:
        points = recorded["collision_points"] @ scene.q2m(recorded["rest_quat"]).T
    assert contains(quad, points[:, :2] - obj["c_xy"])


def test_thin_target_fits_channel_without_shrinking_collision_geometry(scene):
    obj = scene.info("brush")
    blocked = channel()
    assert any(
        overlap(corners((-obj["r_xy"], obj["r_xy"], -obj["r_xy"], obj["r_xy"]), 0.7, 0, 0), q, m) for q, m in blocked
    )
    env = scene.sampler([obj], [(0.7, 0, 0)])
    result = env._place_objs(blocked)
    assert result == [(obj, (0.7, 0.0), 0.0)]
    quad = placed_quad(scene, obj, result[0][1], result[0][2])
    assert all(not overlap(quad, q, margin) for q, margin in blocked)


def test_yaw_that_intersects_static_obstacle_is_rejected(scene):
    obj = scene.info("brush")
    env = scene.sampler([obj], [(0.7, 0, np.pi / 2), (0.7, 0, 0)])
    assert env._place_objs(channel())[0][2] == 0


def test_rotated_table_overhang_is_rejected(scene):
    obj = scene.info("brush")
    env = scene.sampler([obj], [(0.4, 0, 0), (0.4, 0, np.pi / 2)])
    result = env._place_objs([])
    assert result[0][2] == np.pi / 2
    quad = placed_quad(scene, obj, result[0][1], result[0][2])
    assert quad[:, 0].min() >= scene.module.OBJ_REGION["x"][0]


@pytest.mark.parametrize("second_yaw, rejected_y, accepted_y", [(0.0, 0.045, 0.09), (np.pi / 2, 0.09, 0.15)])
def test_object_intersection_and_required_gap_are_rejected(scene, second_yaw, rejected_y, accepted_y):
    first, second = scene.info("first"), scene.info("second")
    env = scene.sampler([first, second], [(0.7, 0, 0), (0.7, rejected_y, second_yaw), (0.7, accepted_y, second_yaw)])
    result = env._place_objs([])
    assert result[1][1] == (0.7, accepted_y)
    first_quad = placed_quad(scene, first, result[0][1], result[0][2])
    second_quad = placed_quad(scene, second, result[1][1], result[1][2])
    assert not overlap(first_quad, second_quad, scene.module.OBJ_REGION["gap"])


def test_impossible_required_target_raises_instead_of_being_skipped(scene):
    obj = scene.info("required")
    env = scene.sampler([obj], [(0.7, 0, 0), (0.7, 0.1, 0)])
    with pytest.raises(RuntimeError, match="could not place the target objects"):
        env._place_objs([(corners((-1, 1, -1, 1), 0.7, 0, 0), 0.03)])


def test_unplaced_distractor_count_and_pool_stay_honest(scene):
    target, distractor = scene.info("target"), scene.info("distractor")
    env = scene.sampler([target], [(0.7, 0, 0), (0.7, 0, 0), (0.7, 0, 0)], [distractor])
    assert len(env._place_objs([])) == 1
    assert env.n_dis == 0
    assert env._dpool == []


@pytest.mark.parametrize("seed", [2, 84, 90], ids=["bowl", "tray", "bag"])
def test_recorded_target_footprints_fit_unchanged_static_layout(scene, monkeypatch, seed):
    fixtures = json.loads((Path(__file__).parent / "fixtures/tongs_placement_scenes.json").read_text())
    fixture = fixtures[str(seed)]
    targets = fixture["targets"]
    monkeypatch.setattr(
        scene.cls, "_object_footprint", staticmethod(lambda obj: np.asarray(obj["collision_footprint"]))
    )
    scene.module.OBJ_REGION.update(tries=400, restarts=40)
    env = scene.sampler(targets, np.random.default_rng(fixture["pose_rng_seed"]))
    env._RR["poses"].bit_generator.state = fixture["pose_rng_state"]
    blocked = [(np.asarray(row["quad"]), row["margin"]) for row in fixture["blocked"]]
    result = env._place_objs(blocked)
    assert [placed["name"] for placed, _, _ in result] == [obj["name"] for obj in targets]
    occupied = []
    for obj, xy, yaw in result:
        quad = placed_quad(scene, obj, xy, yaw)
        assert all(not overlap(quad, q, margin) for q, margin in blocked)
        assert all(not overlap(quad, q, scene.module.OBJ_REGION["gap"]) for q in occupied)
        assert np.all(quad.min(0) >= [0.33, -0.51])
        assert np.all(quad.max(0) <= [1.11, 0.51])
        occupied.append(quad)


@pytest.fixture
def joint_scene(scene, monkeypatch):
    env = scene.sampler([scene.info("required")], np.random.default_rng(9))
    env.dest, env.nb = "tray", 0
    env.rec = {"kind": "tray", "scale": 1.0}
    env.layout = {"draw": 0}
    env._R = {"scene_layout": np.random.default_rng(7)}
    env._pick_blocked = lambda: []
    env._rec_rect = lambda: (-0.1, 0.1, -0.1, 0.1)
    env._place_rec_shrink = lambda blocked: (0.7, 0.3, 0.0)
    module = sys.modules["bread_env_v3"]
    module.LAYOUT_TONGS_L = 0.31
    draws = []

    def sample_layout():
        draws.append(len(draws) + 1)
        return {"draw": draws[-1]}

    env._sample_layout = sample_layout
    return env, draws


def test_tong_layout_preserves_native_clearance_and_faces_away(scene, monkeypatch):
    env = scene.sampler([], np.random.default_rng(9))
    env._R = {"scene_layout": np.random.default_rng(7)}
    native = sys.modules["bread_env_v3"]
    native.LAYOUT_TONGS_L = 0.31
    native.LAYOUT = {
        "tongs": {"y": (-0.48, 0.48), "yaw": (-np.pi, np.pi), "reach": 0.55},
        "tray": {"reach": 0.56},
        "margin": 0.03,
    }
    calls = []

    def draw(rng, length, *, cfg):
        assert rng is env._R["scene_layout"] and length == 0.31
        assert cfg["tongs"] == {"y": (-0.48, -0.06), "yaw": (0.0, 0.0), "reach": 0.55}
        assert cfg["tray"] == native.LAYOUT["tray"] and cfg["margin"] == 0.03
        calls.append(cfg)
        return {"tongs": [0.65, -0.27, 0.0]}

    monkeypatch.setattr(sys.modules["bread_env_v4"], "sample_layout_robot", draw, raising=False)
    first, second = env._sample_layout(), env._sample_layout()
    assert first == second and len(calls) == 2
    assert native.LAYOUT["tongs"]["yaw"] == (-np.pi, np.pi)
    assert native.LAYOUT["tongs"]["y"] == (-0.48, 0.48)


def test_scene_resamples_layout_without_dropping_targets_or_accumulating_shrink(scene, joint_scene):
    env, draws = joint_scene
    targets = list(env._tpool)
    seen = []

    def place(blocked):
        seen.append((env.layout["draw"], env.rec["scale"], list(env._tpool)))
        if env.layout["draw"] == 0:
            env.rec["scale"] = 0.6
            raise scene.module._PlacementError("crowded layout")
        return [(targets[0], (0.7, 0.0), 0.0)]

    env._place_objs = place
    placements, pose = env._place_scene()
    assert placements == [(targets[0], (0.7, 0.0), 0.0)]
    assert pose == (0.7, 0.3, 0.0)
    assert seen == [(0, 1.0, targets), (1, 1.0, targets)]
    assert draws == [1] and env._layout_attempts == 2
    assert env.rec["pose"] == [0.7, 0.3, 0.0]


def test_feasible_initial_scene_does_not_advance_layout_stream(joint_scene):
    env, draws = joint_scene
    expected = [(env._tpool[0], (0.7, 0.0), 0.0)]
    env._place_objs = lambda blocked: expected
    assert env._place_scene() == (expected, (0.7, 0.3, 0.0))
    assert draws == [] and env._layout_attempts == 1


def test_scene_resampling_does_not_swallow_unrelated_runtime_error(joint_scene):
    env, draws = joint_scene

    def broken(blocked):
        raise RuntimeError("broken collision data")

    env._place_objs = broken
    with pytest.raises(RuntimeError, match="broken collision data"):
        env._place_scene()
    assert draws == []


def test_scene_resampling_exhaustion_is_bounded_and_explicit(scene, joint_scene, monkeypatch):
    from abc_sim import RandomizationSamplingError

    env, draws = joint_scene
    monkeypatch.setattr(scene.module, "SCENE_LAYOUT_ATTEMPTS", 3)

    def impossible(blocked):
        raise scene.module._PlacementError("required target cannot fit")

    env._place_objs = impossible
    with pytest.raises(RandomizationSamplingError, match="after 3 scene layouts") as caught:
        env._place_scene()
    assert isinstance(caught.value.__context__, scene.module._PlacementError)
    assert draws == [1, 2] and env._layout_attempts == 3
