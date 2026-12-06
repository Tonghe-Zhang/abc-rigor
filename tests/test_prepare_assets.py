"""Named scene installation includes the meshes needed by the tower task."""

import unittest
import json
import shutil
import sys
import types
from pathlib import Path

import pytest
import tyro
import prepare
from abc_sim import asset_source


class PrepareAssetsTests(unittest.TestCase):
    def test_tower_task_resolves_the_building_block_package(self):
        self.assertEqual(
            prepare.sim_task_packages(["build_wood_block_tower"]),
            {"i2rt_yam", "building_blocks"},
        )
        self.assertIn("building_blocks", prepare.load_sim_manifest())

    def test_marker_drawer_tasks_resolve_both_mesh_packages(self):
        for level in ("top", "middle", "bottom"):
            self.assertEqual(
                prepare.sim_task_packages([f"put_markers_in_{level}_drawer"]),
                {"i2rt_yam", "drawer", "marker"},
            )


@pytest.fixture
def snapshot_pack(tmp_path, monkeypatch):
    source = tmp_path / "delivered"
    source.mkdir()
    (source / "scene.xml").write_text("<mujoco/>")
    (source / "mesh.bin").write_bytes(b"approved mesh")
    root = tmp_path / "snapshots"
    root.mkdir()
    pack = asset_source.AssetPack(name="fixture-pack", archive="delivered")
    manifest = asset_source.local_asset_manifest(source)
    plugins = types.ModuleType("abc_sim.plugins")
    plugins.maybe_get_external_task = lambda _: types.SimpleNamespace(assets=(pack,))
    monkeypatch.setitem(sys.modules, "abc_sim.plugins", plugins)
    monkeypatch.delenv("ABC_SIM_ASSET_SOURCE_FIXTURE_PACK", raising=False)
    monkeypatch.setattr(prepare, "resolve_sim_task", lambda name: name)
    return source, root, pack, {pack.name: manifest}, plugins


def test_prepare_snapshot_then_verify_without_source(
    snapshot_pack, capsys, monkeypatch
):
    source, root, pack, manifests, _ = snapshot_pack
    paths = prepare.prefetch_external_task_assets(
        "fixture",
        str(source.parent),
        snapshot_root=root,
        snapshot_manifests=manifests,
    )
    content = root / pack.name / "content"
    assert paths == {pack.name: content}
    copied = content / "mesh.bin"
    assert copied.read_bytes() == (source / "mesh.bin").read_bytes()
    assert copied.stat().st_ino != (source / "mesh.bin").stat().st_ino
    assert copied.stat().st_nlink == 1
    assert f"ABC_SIM_ASSET_SOURCE_FIXTURE_PACK={content}" in capsys.readouterr().out
    shutil.rmtree(source)

    def no_source(*_args, **_kwargs):
        raise AssertionError("A published snapshot must not consult its source.")

    monkeypatch.setattr(asset_source.AssetPack, "location", no_source)
    assert (
        prepare.prefetch_external_task_assets(
            "fixture",
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
        == paths
    )
    assert copied.read_bytes() == b"approved mesh"


def test_snapshot_mode_keeps_default_resolution_explicit(snapshot_pack, monkeypatch):
    _, _, _, _, _ = snapshot_pack
    calls = []
    monkeypatch.setattr(
        asset_source.AssetPack,
        "path",
        lambda self, source: calls.append(source) or Path("/fixture/default"),
    )
    assert prepare.prefetch_external_task_assets("fixture", "existing-source")
    assert calls == ["existing-source"]


def test_all_task_pack_manifests_required_before_copy(snapshot_pack):
    source, root, pack, manifests, plugins = snapshot_pack
    plugins.maybe_get_external_task = lambda _: types.SimpleNamespace(
        assets=(pack, asset_source.AssetPack(name="missing", archive="missing"))
    )
    with pytest.raises(ValueError, match="exactly match requested packs"):
        prepare.prefetch_external_task_assets(
            "fixture",
            str(source.parent),
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("extra", [False, True])
def test_requested_union_rejects_missing_or_unknown_mapping_before_copy(
    snapshot_pack, extra
):
    source, root, _, manifests, plugins = snapshot_pack
    if extra:
        manifests = {**manifests, "unrequested": next(iter(manifests.values()))}
    else:
        existing = plugins.maybe_get_external_task("fixture")
        plugins.maybe_get_external_task = lambda scene: (
            existing
            if scene == "fixture"
            else types.SimpleNamespace(
                assets=(asset_source.AssetPack(name="second", archive="second"),)
            )
        )
    with pytest.raises(ValueError, match="exactly match requested packs"):
        prepare.sim_task_packages(
            ("fixture", "second") if not extra else ("fixture",),
            str(source.parent),
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("scene", ["bottles", "empty-external"])
def test_snapshot_mode_accepts_empty_selected_pack_set(
    snapshot_pack, monkeypatch, scene
):
    _, root, _, _, plugins = snapshot_pack
    plugins.maybe_get_external_task = lambda _: types.SimpleNamespace(assets=())
    if scene == "bottles":
        monkeypatch.setitem(sys.modules, "abc_sim.plugins", None)
    selected, paths = prepare.sim_task_packages(
        (scene,),
        snapshot_root=root,
        snapshot_manifests={},
    )
    assert selected == set(prepare.SIM_BASE_PACKAGES)
    assert paths == {}
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("kind", ["partial", "corrupt"])
def test_existing_bad_snapshot_never_recopied(snapshot_pack, monkeypatch, kind):
    source, root, pack, manifests, _ = snapshot_pack
    destination = root / pack.name
    if kind == "partial":
        destination.mkdir()
    else:
        content = asset_source.prepare_local_snapshot(
            source, destination, expected_manifest=manifests[pack.name]
        )
        (content / "mesh.bin").chmod(0o600)
        (content / "mesh.bin").write_bytes(b"corrupted")

    def no_repair(*_args, **_kwargs):
        raise AssertionError("A rejected snapshot must not be repaired or replaced.")

    monkeypatch.setattr(asset_source, "prepare_local_snapshot", no_repair)
    with pytest.raises(ValueError):
        prepare.prefetch_external_task_assets(
            "fixture",
            str(source.parent),
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
    assert destination.is_dir()


@pytest.mark.parametrize(
    "source", ["https://example.invalid/assets", "s3://bucket/assets", "relative"]
)
def test_snapshot_mode_rejects_nonlocal_source_without_downloading(
    snapshot_pack, monkeypatch, source
):
    _, root, _, manifests, _ = snapshot_pack

    def no_download(*_args, **_kwargs):
        raise AssertionError(
            "Snapshot preparation must not download or resolve a pack."
        )

    monkeypatch.setattr(asset_source, "resolve", no_download)
    with pytest.raises(ValueError, match="Snapshot paths must be absolute"):
        prepare.prefetch_external_task_assets(
            "fixture",
            source,
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(
    "name,subdir", [("../escape", ""), ("safe", "../escape"), ("safe", "/escape")]
)
def test_snapshot_pack_paths_cannot_escape_container(snapshot_pack, name, subdir):
    source, root, _, manifests, plugins = snapshot_pack
    pack = asset_source.AssetPack(name=name, archive="delivered", subdir=subdir)
    plugins.maybe_get_external_task = lambda _: types.SimpleNamespace(assets=(pack,))
    with pytest.raises(ValueError, match="Unsafe snapshot"):
        prepare.prefetch_external_task_assets(
            "fixture",
            str(source.parent),
            snapshot_root=root,
            snapshot_manifests={name: next(iter(manifests.values()))},
        )
    assert list(root.iterdir()) == []


def test_snapshot_symlink_source_is_rejected(snapshot_pack, tmp_path):
    source, root, _, manifests, _ = snapshot_pack
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "delivered").symlink_to(source, target_is_directory=True)
    with pytest.raises(OSError):
        prepare.prefetch_external_task_assets(
            "fixture",
            str(alias),
            snapshot_root=root,
            snapshot_manifests=manifests,
        )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("mode", ["sim_task", "sim_bundle", "sim_data"])
def test_existing_prepare_sim_threads_snapshot_options(
    snapshot_pack, tmp_path, monkeypatch, capsys, mode
):
    source, root, pack, manifests, _ = snapshot_pack
    manifest_path = tmp_path / "approved-manifests.json"
    manifest_path.write_text(json.dumps(manifests))
    monkeypatch.setattr(prepare, "load_sim_manifest", lambda: {})
    monkeypatch.setattr(prepare, "sim_data_scenes", lambda names: names)
    config = prepare.PrepareConfig(
        **{mode: ("fixture",)},
        sim_asset_source=str(source.parent),
        sim_asset_snapshot_root=root,
        sim_asset_snapshot_manifests=manifest_path,
    )
    assert prepare.prepare_sim(config) == 0
    assert (root / pack.name / "content" / "mesh.bin").read_bytes() == b"approved mesh"
    bindings = [
        line.removeprefix("[snapshot-bindings] ")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[snapshot-bindings] ")
    ]
    assert bindings == [
        json.dumps({pack.name: str(root / pack.name / "content")}, sort_keys=True)
    ]


def test_existing_cli_parses_snapshot_options(tmp_path):
    config = tyro.cli(
        prepare.PrepareConfig,
        args=[
            "--sim-task",
            "fixture",
            "--sim-asset-snapshot-root",
            str(tmp_path / "snapshots"),
            "--sim-asset-snapshot-manifests",
            str(tmp_path / "manifests.json"),
        ],
    )
    assert config.sim_task == ("fixture",)
    assert config.sim_asset_snapshot_root == tmp_path / "snapshots"
    assert config.sim_asset_snapshot_manifests == tmp_path / "manifests.json"


def test_snapshot_options_must_be_paired(snapshot_pack):
    _, root, _, _, _ = snapshot_pack
    with pytest.raises(ValueError, match="supplied together"):
        prepare.prepare_sim(
            prepare.PrepareConfig(sim_task=("fixture",), sim_asset_snapshot_root=root)
        )


if __name__ == "__main__":
    unittest.main()
