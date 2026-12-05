"""Concurrent workers see a fully published cap portable without writing the asset pack."""

from __future__ import annotations

import hashlib
import importlib
import json
import lzma
import multiprocessing
import os
import time
from pathlib import Path

import pytest


def _cold_cache_worker(root, cache, barrier, report):
    os.environ["ABC_SIM_ASSET_SOURCE_CAP_OPEN"] = str(root)
    os.environ["ABC_SIM_CACHE_DIR"] = str(cache)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
    cap = importlib.import_module("abc_cap_tasks")
    original = cap.os.symlink

    def slow_symlink(source, destination):
        # Expose overlapping creation if the cold-cache critical section is not serialized.
        time.sleep(0.03)
        original(source, destination)

    cap.os.symlink = slow_symlink
    barrier.wait(timeout=30)
    port = Path(cap._work_port())
    names = sorted(p.name for p in root.iterdir() if not p.name.startswith("scene.mjb"))
    artifacts = {name: (port / name).read_text() for name in names}
    Path(report).write_text(
        json.dumps(
            {
                "port": str(port),
                "scene_sha256": hashlib.sha256((port / "scene.mjb").read_bytes()).hexdigest(),
                "artifacts": artifacts,
                "symlinks": {name: (port / name).is_symlink() for name in names},
                "temporary_files": [p.name for p in port.glob("*.tmp")],
            }
        )
    )


@pytest.mark.parametrize("compressed", [False, True])
def test_cap_work_port_cold_cache_is_complete_across_processes(tmp_path, compressed):
    root, cache = tmp_path / "portable", tmp_path / "cache"
    root.mkdir()
    scene = bytes(range(256)) * 1024
    (root / ("scene.mjb.xz" if compressed else "scene.mjb")).write_bytes(lzma.compress(scene) if compressed else scene)
    artifacts = {f"artifact_{i:02}.json": json.dumps({"asset": i}) for i in range(16)}
    for name, content in artifacts.items():
        (root / name).write_text(content)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(3)
    reports = [tmp_path / f"worker{i}.json" for i in range(2)]
    workers = [ctx.Process(target=_cold_cache_worker, args=(root, cache, barrier, report)) for report in reports]
    try:
        for worker in workers:
            worker.start()
        barrier.wait(timeout=30)
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
    results = [json.loads(report.read_text()) for report in reports]
    assert results[0] == results[1]
    assert results[0]["scene_sha256"] == hashlib.sha256(scene).hexdigest()
    assert results[0]["artifacts"] == artifacts
    assert all(results[0]["symlinks"].values())
    assert not results[0]["temporary_files"]
    assert sorted(p.name for p in root.iterdir()) == sorted([*artifacts, "scene.mjb.xz" if compressed else "scene.mjb"])
