"""Local snapshot integrity checks using small isolated filesystem fixtures."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "abc_sim" / "asset_source.py"
SPEC = importlib.util.spec_from_file_location("_asset_source_snapshot_test", SOURCE)
assets = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = assets
SPEC.loader.exec_module(assets)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    (root / "code").mkdir(parents=True)
    (root / "empty").mkdir()
    (root / "code" / "task.py").write_bytes(b"RELEASE = 'original'\n")
    (root / "catalogue.json").write_text('{"mesh": "object.bin"}\n')
    (root / "object.bin").write_bytes(bytes(range(256)) * 8)
    (root / "zero").touch()
    return root


def prepare(source, tmp_path):
    manifest = assets.local_asset_manifest(source)
    destination = tmp_path / "snapshot"
    content = assets.prepare_local_snapshot(
        source, destination, expected_manifest=manifest
    )
    return manifest, destination, content


def test_independent_copy_survives_source_removal(source, tmp_path):
    manifest, destination, content = prepare(source, tmp_path)
    assert content == destination / "content"
    assert json.loads((destination / "manifest.json").read_text()) == manifest
    assert (content / "empty").is_dir()
    for relative in manifest["files"]:
        original, copied = source / relative, content / relative
        assert original.read_bytes() == copied.read_bytes()
        assert (original.stat().st_dev, original.stat().st_ino) != (
            copied.stat().st_dev,
            copied.stat().st_ino,
        )
        assert copied.stat().st_nlink == 1
    shutil.rmtree(source)
    assert (
        assets.verify_local_snapshot(destination, expected_manifest=manifest) == content
    )


@pytest.mark.parametrize("existing", ["empty", "directory", "file", "symlink"])
def test_never_overwrites_existing_destination(source, tmp_path, existing):
    manifest = assets.local_asset_manifest(source)
    destination = tmp_path / "snapshot"
    if existing in {"empty", "directory"}:
        destination.mkdir()
        if existing == "directory":
            (destination / "keep").write_text("owned elsewhere")
    elif existing == "file":
        destination.write_text("owned elsewhere")
    else:
        destination.symlink_to(source, target_is_directory=True)
    before = destination.lstat()
    with pytest.raises(FileExistsError):
        assets.prepare_local_snapshot(source, destination, expected_manifest=manifest)
    assert destination.lstat() == before
    assert not (source / "manifest.json").exists()
    if existing == "directory":
        assert (destination / "keep").read_text() == "owned elsewhere"


@pytest.mark.parametrize("kind", ["file", "directory", "ancestor"])
def test_rejects_symlinks_without_reading_their_targets(source, tmp_path, kind):
    external = tmp_path / "external"
    external.mkdir()
    (external / "secret").write_text("must not copy")
    if kind == "file":
        (source / "link").symlink_to(external / "secret")
    elif kind == "directory":
        (source / "link").symlink_to(external, target_is_directory=True)
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(source, target_is_directory=True)
        source = alias
    with pytest.raises((ValueError, OSError)):
        assets.local_asset_manifest(source)
    assert (external / "secret").read_text() == "must not copy"


def test_rejects_symlink_destination_parent(source, tmp_path):
    manifest = assets.local_asset_manifest(source)
    target = tmp_path / "outside"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        assets.prepare_local_snapshot(
            source, alias / "snapshot", expected_manifest=manifest
        )
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    ["../outside", "/outside", "a/../../outside", "./object.bin", "a//b", "a\\b"],
)
def test_rejects_manifest_path_escape(source, tmp_path, name):
    manifest = assets.local_asset_manifest(source)
    manifest["files"][name] = manifest["files"].pop("object.bin")
    with pytest.raises(ValueError):
        assets.prepare_local_snapshot(
            source, tmp_path / "snapshot", expected_manifest=manifest
        )
    assert not (tmp_path / "snapshot").exists()


def test_rejects_destination_inside_source_and_parent_traversal(source):
    manifest = assets.local_asset_manifest(source)
    for destination in (source / "snapshot", source / ".." / "snapshot"):
        with pytest.raises(ValueError):
            assets.prepare_local_snapshot(
                source, destination, expected_manifest=manifest
            )
    assert set(source.iterdir()) == {
        source / name
        for name in ("code", "empty", "catalogue.json", "object.bin", "zero")
    }


def test_rejects_special_file(source):
    os.mkfifo(source / "pipe")
    with pytest.raises(ValueError, match="regular files"):
        assets.local_asset_manifest(source)


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "changed", "empty-directory", "symlink"]
)
def test_verification_detects_snapshot_changes(source, tmp_path, mutation):
    manifest, destination, content = prepare(source, tmp_path)
    if mutation == "missing":
        (content / "object.bin").unlink()
    elif mutation == "extra":
        (content / "unexpected").write_text("extra")
    elif mutation == "changed":
        (content / "object.bin").chmod(0o600)
        (content / "object.bin").write_bytes(b"x" * 2048)
    elif mutation == "empty-directory":
        (content / "empty").rmdir()
    else:
        (content / "object.bin").unlink()
        (content / "object.bin").symlink_to(source / "object.bin")
    with pytest.raises(ValueError):
        assets.verify_local_snapshot(destination, expected_manifest=manifest)


def test_copy_mutation_fails_and_keeps_incomplete_artifact(
    source, tmp_path, monkeypatch
):
    manifest = assets.local_asset_manifest(source)
    original = assets._snapshot_file
    mutated = False

    def copy_then_mutate(parent, name, before, target):
        nonlocal mutated
        result = original(parent, name, before, target)
        if target is not None and not mutated:
            mutated = True
            (source / "object.bin").write_bytes(b"x" * 2048)
        return result

    monkeypatch.setattr(assets, "_snapshot_file", copy_then_mutate)
    destination = tmp_path / "snapshot"
    with pytest.raises(RuntimeError, match="incomplete destination retained"):
        assets.prepare_local_snapshot(source, destination, expected_manifest=manifest)
    assert mutated
    assert destination.is_dir()
    assert (destination / "content").is_dir()
    assert not (destination / "manifest.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        assets.verify_local_snapshot(destination, expected_manifest=manifest)


def test_directory_mutation_during_copy_is_rejected(source, tmp_path, monkeypatch):
    manifest = assets.local_asset_manifest(source)
    original = assets._snapshot_file

    def copy_then_add(parent, name, before, target):
        result = original(parent, name, before, target)
        if target is not None:
            (source / "new").write_text("appeared during copy")
        return result

    monkeypatch.setattr(assets, "_snapshot_file", copy_then_add)
    destination = tmp_path / "snapshot"
    with pytest.raises(RuntimeError):
        assets.prepare_local_snapshot(source, destination, expected_manifest=manifest)
    assert not (destination / "manifest.json").exists()


def test_wrong_expected_content_rejected_before_destination_creation(source, tmp_path):
    manifest = assets.local_asset_manifest(source)
    manifest["files"]["object.bin"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="expected manifest"):
        assets.prepare_local_snapshot(
            source, tmp_path / "snapshot", expected_manifest=manifest
        )
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize(
    "mutation", ["missing-marker", "marker-only", "different-marker", "container-extra"]
)
def test_completion_marker_never_substitutes_for_verification(
    source, tmp_path, mutation
):
    manifest, destination, content = prepare(source, tmp_path)
    if mutation == "missing-marker":
        (destination / "manifest.json").unlink()
    elif mutation == "marker-only":
        shutil.rmtree(content)
    elif mutation == "different-marker":
        other = copy.deepcopy(manifest)
        other["files"]["object.bin"]["sha256"] = "0" * 64
        (destination / "manifest.json").chmod(0o600)
        (destination / "manifest.json").write_bytes(
            assets._snapshot_manifest_bytes(other)
        )
    else:
        (destination / "unexpected").touch()
    with pytest.raises(ValueError):
        assets.verify_local_snapshot(destination, expected_manifest=manifest)


def test_ordinary_local_resolve_remains_in_place(source):
    assert assets.resolve(str(source)) == source
    assert assets.resolve(source.as_uri()) == source


def test_rejects_destination_parent_alias_to_source(source, tmp_path, monkeypatch):
    manifest = assets.local_asset_manifest(source)
    parent = tmp_path / "alias"
    parent.mkdir()
    original = assets._snapshot_directory

    @contextlib.contextmanager
    def aliased_directory(path):
        with original(source / "code" if path == parent else path) as descriptor:
            yield descriptor

    monkeypatch.setattr(assets, "_snapshot_directory", aliased_directory)
    with pytest.raises(ValueError, match="aliases a source directory"):
        assets.prepare_local_snapshot(
            source, parent / "snapshot", expected_manifest=manifest
        )
    assert not (source / "code" / "snapshot").exists()
    assert list(parent.iterdir()) == []


@pytest.mark.parametrize("redirect_when", ["copying", "after-publication"])
def test_detects_replaced_destination_parent(
    source, tmp_path, monkeypatch, redirect_when
):
    manifest = assets.local_asset_manifest(source)
    parent, moved = tmp_path / "destination-parent", tmp_path / "moved-parent"
    parent.mkdir()
    destination = parent / "snapshot"
    redirected = False

    def redirect_parent():
        nonlocal redirected
        parent.rename(moved)
        (destination / "content").mkdir(parents=True)
        (destination / "content" / "foreign").write_text("preserve")
        redirected = True

    if redirect_when == "copying":
        original = assets._snapshot_file

        def copy_then_redirect(parent, name, before, target):
            result = original(parent, name, before, target)
            if target is not None and not redirected:
                redirect_parent()
            return result

        monkeypatch.setattr(assets, "_snapshot_file", copy_then_redirect)
    else:
        original = assets._snapshot_check_root
        calls = 0

        def check_then_redirect(path, expected):
            nonlocal calls
            calls += 1
            if calls == 2:
                redirect_parent()
            return original(path, expected)

        monkeypatch.setattr(assets, "_snapshot_check_root", check_then_redirect)
    with pytest.raises(RuntimeError, match="incomplete destination retained"):
        assets.prepare_local_snapshot(source, destination, expected_manifest=manifest)
    assert redirected
    assert (destination / "content" / "foreign").read_text() == "preserve"
    assert not (destination / "manifest.json").exists()
    assert (moved / "snapshot" / "content" / "object.bin").read_bytes() == (
        source / "object.bin"
    ).read_bytes()
    if redirect_when == "copying":
        assert not (moved / "snapshot" / "manifest.json").exists()
