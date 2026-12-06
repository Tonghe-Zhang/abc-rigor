"""Download-on-demand asset packs for externally registered tasks.

Large task assets (meshes, textures, flex models) are NOT committed to this repository.  A task declares an
:class:`AssetPack` -- a name plus a relative archive / directory name -- and the *location* the pack is fetched from is
configured at run time, never hard-coded:

    ABC_SIM_ASSET_SOURCE=<base>             base location for every pack
    ABC_SIM_ASSET_SOURCE_<PACK>=<location>  per-pack override (PACK upper-cased, non-alphanumerics -> "_")

``<base>`` / ``<location>`` may be

* a local directory (or ``file://`` URL) holding ``<archive>`` (a ``.tar``/``.tar.gz``/``.tgz``/``.zip`` file, or an
  already-extracted directory),
* an ``http(s)://`` URL prefix (resumable download, optional sha256 / size check),
* an ``s3://`` prefix (fetched with the AWS CLI; credentials are the caller's).

A per-pack override names the pack itself (the archive / directory); the base names the folder that contains it.
Packs are resolved once per machine into ``$ABC_SIM_CACHE_DIR/assets/<pack>-<hash>/`` under a file lock with a
``.complete`` marker; local extracted directories are used in place (no copy).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SOURCE_ENV = "ABC_SIM_ASSET_SOURCE"
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip")
_SNAPSHOT_SCHEMA = "abc-local-asset-snapshot-v1"


def _snapshot_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _snapshot_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(
            "Snapshot paths must be absolute and contain no '..' components."
        )
    return path


@contextlib.contextmanager
def _snapshot_directory(path: Path):
    """Open every directory component without following symbolic links."""
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor
            )
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def _snapshot_check_root(path: Path, expected: os.stat_result) -> None:
    with _snapshot_directory(path) as reopened:
        current = os.fstat(reopened)
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("Snapshot destination path changed during preparation.")


def _snapshot_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    if (
        set(manifest) != {"schema", "directories", "files"}
        or manifest["schema"] != _SNAPSHOT_SCHEMA
    ):
        raise ValueError("Invalid local asset snapshot manifest schema.")
    directories, files = manifest["directories"], manifest["files"]
    if not isinstance(directories, list) or not isinstance(files, dict):
        raise ValueError("Snapshot directories and files must be a list and a mapping.")
    names = [*directories, *files]
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or "\0" in name
            or PurePosixPath(name).is_absolute()
            or ".." in PurePosixPath(name).parts
            or str(PurePosixPath(name)) != name
            or name == "."
        ):
            raise ValueError(f"Invalid relative snapshot path: {name!r}")
    if len(set(names)) != len(names) or directories != sorted(directories):
        raise ValueError("Snapshot paths must be unique, with sorted directories.")
    for name in names:
        parent = str(PurePosixPath(name).parent)
        if parent != "." and parent not in directories:
            raise ValueError(f"Snapshot parent directory is missing: {name}")
    for name, entry in files.items():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"bytes", "sha256"}
            or type(entry["bytes"]) is not int
            or entry["bytes"] < 0
            or not isinstance(entry["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None
        ):
            raise ValueError(f"Invalid snapshot file metadata: {name}")
    return (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _snapshot_file(
    parent: int, name: str, before: os.stat_result, target: int | None
) -> dict[str, Any]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
        if _snapshot_identity(os.fstat(stream.fileno())) != _snapshot_identity(before):
            raise RuntimeError(f"Snapshot source changed before opening: {name}")
        with contextlib.ExitStack() as stack:
            output = None
            if target is not None:
                descriptor = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=target,
                )
                output = stack.enter_context(os.fdopen(descriptor, "wb"))
            remaining, digest = before.st_size, hashlib.sha256()
            while remaining:
                block = stream.read(min(remaining, 1 << 20))
                if not block:
                    raise RuntimeError(
                        f"Snapshot source shortened while reading: {name}"
                    )
                remaining -= len(block)
                digest.update(block)
                if output is not None:
                    output.write(block)
            if stream.read(1) or _snapshot_identity(
                os.fstat(stream.fileno())
            ) != _snapshot_identity(before):
                raise RuntimeError(f"Snapshot source changed while reading: {name}")
            if output is not None:
                output.flush()
                os.fchmod(output.fileno(), 0o400 | (before.st_mode & 0o111))
                os.fsync(output.fileno())
    if _snapshot_identity(
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    ) != _snapshot_identity(before):
        raise RuntimeError(f"Snapshot source path changed while reading: {name}")
    return {"bytes": before.st_size, "sha256": digest.hexdigest()}


def _snapshot_tree(
    root: int, target: int | None = None
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    directories, files, identities = [], {}, {}

    def visit(directory: int, prefix: str, destination: int | None) -> None:
        before = os.fstat(directory)
        identities[prefix] = _snapshot_identity(before)
        for name in sorted(os.listdir(directory)):
            relative = f"{prefix}/{name}" if prefix else name
            item = os.stat(name, dir_fd=directory, follow_symlinks=False)
            identities[relative] = _snapshot_identity(item)
            if stat.S_ISREG(item.st_mode):
                files[relative] = _snapshot_file(directory, name, item, destination)
            elif stat.S_ISDIR(item.st_mode):
                directories.append(relative)
                with contextlib.ExitStack() as stack:
                    child = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=directory,
                    )
                    stack.callback(os.close, child)
                    if _snapshot_identity(os.fstat(child)) != _snapshot_identity(item):
                        raise RuntimeError(
                            f"Snapshot source directory changed: {relative}"
                        )
                    copied = None
                    if destination is not None:
                        os.mkdir(name, mode=0o700, dir_fd=destination)
                        copied = os.open(
                            name,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=destination,
                        )
                        stack.callback(os.close, copied)
                    visit(child, relative, copied)
                if _snapshot_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                ) != _snapshot_identity(item):
                    raise RuntimeError(
                        f"Snapshot source directory path changed: {relative}"
                    )
            else:
                raise ValueError(
                    f"Snapshot entries must be regular files or directories: {relative}"
                )
        if _snapshot_identity(os.fstat(directory)) != _snapshot_identity(before):
            raise RuntimeError(
                f"Snapshot directory changed while reading: {prefix or '.'}"
            )
        if destination is not None:
            os.fsync(destination)

    visit(root, "", target)
    manifest = {
        "schema": _SNAPSHOT_SCHEMA,
        "directories": sorted(directories),
        "files": files,
    }
    _snapshot_manifest_bytes(manifest)
    return manifest, identities


def local_asset_manifest(source: str | Path) -> dict[str, Any]:
    """Hash a stable local directory, including empty directories and every regular file.

    Symbolic links and special files are rejected. This records observed bytes; it
    does not establish release provenance or qualify references outside the tree.
    """
    source = _snapshot_path(source)
    with _snapshot_directory(source) as directory:
        manifest, identities = _snapshot_tree(directory)
        repeated, current = _snapshot_tree(directory)
        with _snapshot_directory(source) as reopened:
            root_identity = _snapshot_identity(os.fstat(reopened))
        if (manifest, identities) != (repeated, current) or root_identity != identities[
            ""
        ]:
            raise RuntimeError("Asset source changed during inventory.")
        return manifest


def prepare_local_snapshot(
    source: str | Path, destination: str | Path, *, expected_manifest: dict[str, Any]
) -> Path:
    """Copy a manifest-bound local tree into a fresh owned snapshot container.

    Return its ``content`` directory only after complete byte verification and
    exclusive publication of ``manifest.json``. The destination parent must
    already exist. Existing destinations are never reused or overwritten.
    Failed preparations retain their incomplete destination for inspection.

    The caller must separately qualify asset-reference closure and the intended
    release, and retain the snapshot for every live consumer. This function
    grants no asset or simulator qualification and performs no network access.
    Stability checks cover observed filesystem endpoints; they do not provide
    atomicity against an uncooperative writer. Consumers must keep generated
    files, including Python bytecode, outside the verified content tree.
    """
    source, destination = _snapshot_path(source), _snapshot_path(destination)
    expected = _snapshot_manifest_bytes(expected_manifest)
    if destination == source or destination.is_relative_to(source):
        raise ValueError("A snapshot destination cannot be inside its source.")
    with (
        _snapshot_directory(source) as original,
        _snapshot_directory(destination.parent) as parent,
    ):
        before, identities = _snapshot_tree(original)
        if _snapshot_manifest_bytes(before) != expected:
            raise ValueError("Asset source does not match the expected manifest.")
        parent_identity = os.fstat(parent)
        if any(
            stat.S_ISDIR(identity[2])
            and identity[:2] == (parent_identity.st_dev, parent_identity.st_ino)
            for identity in identities.values()
        ):
            raise ValueError("Snapshot destination parent aliases a source directory.")
        os.mkdir(destination.name, mode=0o700, dir_fd=parent)
        try:
            with _snapshot_directory(destination) as container:
                container_identity = os.fstat(container)
                os.mkdir("content", mode=0o700, dir_fd=container)
                copied = os.open(
                    "content",
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=container,
                )
                try:
                    observed, during = _snapshot_tree(original, copied)
                    verified, _ = _snapshot_tree(copied)
                    after, current = _snapshot_tree(original)
                    with _snapshot_directory(source) as reopened:
                        root_identity = _snapshot_identity(os.fstat(reopened))
                    if (
                        any(
                            _snapshot_manifest_bytes(value) != expected
                            for value in (observed, verified, after)
                        )
                        or identities != during
                        or identities != current
                        or root_identity != identities[""]
                    ):
                        raise RuntimeError(
                            "Asset source changed while copying or snapshot verification failed."
                        )
                finally:
                    os.close(copied)
                visible = os.stat(
                    destination.name, dir_fd=parent, follow_symlinks=False
                )
                if (visible.st_dev, visible.st_ino) != (
                    container_identity.st_dev,
                    container_identity.st_ino,
                ):
                    raise RuntimeError(
                        "Snapshot destination changed during preparation."
                    )
                _snapshot_check_root(destination, container_identity)
                descriptor = os.open(
                    "manifest.json",
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o400,
                    dir_fd=container,
                )
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(expected)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(container)
                os.fsync(parent)
                _snapshot_check_root(destination, container_identity)
        except Exception as error:
            raise RuntimeError(
                f"Snapshot preparation failed; incomplete destination retained at {destination}"
            ) from error
    return destination / "content"


def verify_local_snapshot(
    destination: str | Path, *, expected_manifest: dict[str, Any]
) -> Path:
    """Verify a published snapshot's exact inventory and contents against an external manifest.

    A completion marker alone is insufficient. Verification never repairs a
    snapshot or falls back to the original source. Reference closure, release
    provenance and lifetime retention remain separate caller responsibilities.
    """
    destination = _snapshot_path(destination)
    expected = _snapshot_manifest_bytes(expected_manifest)
    with _snapshot_directory(destination) as container:
        before = _snapshot_identity(os.fstat(container))
        if set(os.listdir(container)) != {"content", "manifest.json"}:
            raise ValueError(
                "Snapshot is incomplete or contains unexpected container entries."
            )
        item = os.stat("manifest.json", dir_fd=container, follow_symlinks=False)
        if not stat.S_ISREG(item.st_mode) or item.st_size != len(expected):
            raise ValueError("Snapshot completion manifest is invalid.")
        actual = _snapshot_file(container, "manifest.json", item, None)
        if actual["sha256"] != hashlib.sha256(expected).hexdigest():
            raise ValueError(
                "Snapshot completion manifest differs from the expected manifest."
            )
        content = os.open(
            "content", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=container
        )
        try:
            observed, identities = _snapshot_tree(content)
            repeated, current = _snapshot_tree(content)
            visible = os.stat("content", dir_fd=container, follow_symlinks=False)
            if (
                _snapshot_manifest_bytes(observed) != expected
                or observed != repeated
                or identities != current
                or _snapshot_identity(visible) != identities[""]
            ):
                raise ValueError(
                    "Snapshot inventory or file contents differ from the expected manifest."
                )
        finally:
            os.close(content)
        with _snapshot_directory(destination) as reopened:
            current_root = _snapshot_identity(os.fstat(reopened))
        if before != _snapshot_identity(os.fstat(container)) or before != current_root:
            raise RuntimeError("Snapshot container changed during verification.")
    return destination / "content"


def cache_root() -> Path:
    base = os.environ.get("ABC_SIM_CACHE_DIR") or Path.home() / ".cache" / "abc_sim"
    return Path(base) / "assets"


def _env_key(name: str) -> str:
    return f"{SOURCE_ENV}_" + re.sub(r"[^A-Za-z0-9]", "_", name).upper()


@dataclass(frozen=True)
class AssetPack:
    """A named bundle of task assets fetched on first use.

    ``archive`` is the file or directory name relative to the configured source (e.g. ``"bread_tongs_v2.tar.gz"`` or
    ``"bread_tongs_v2"``).  ``subdir`` selects a folder inside the extracted pack as the returned root.
    """

    name: str
    archive: str
    sha256: str | None = None
    size: int | None = None
    subdir: str = ""

    def location(self, source: str | None = None) -> str:
        """The configured location of this pack (raises when nothing is configured)."""
        override = os.environ.get(_env_key(self.name))
        if override:
            return override
        base = source or os.environ.get(SOURCE_ENV)
        if not base:
            raise RuntimeError(
                f"asset pack {self.name!r} has no source: set {SOURCE_ENV}=<dir | http(s):// | s3:// prefix> "
                f"(or {_env_key(self.name)}=<location of {self.archive}>)"
            )
        return _join(base, self.archive)

    def path(self, source: str | None = None) -> Path:
        """Local root of the pack, fetching / extracting it once if needed."""
        root = resolve(
            self.location(source), name=self.name, sha256=self.sha256, size=self.size
        )
        out = root / self.subdir if self.subdir else root
        if not out.exists():
            raise FileNotFoundError(
                f"asset pack {self.name!r}: no {self.subdir!r} in {root}"
            )
        return out


def _join(base: str, rel: str) -> str:
    if "://" in base:
        return base.rstrip("/") + "/" + rel.lstrip("/")
    return str(Path(base).expanduser() / rel)


def _is_archive(loc: str) -> bool:
    return loc.lower().rstrip("/").endswith(_ARCHIVE_SUFFIXES)


def resolve(
    location: str,
    *,
    name: str = "pack",
    sha256: str | None = None,
    size: int | None = None,
) -> Path:
    """Local directory for ``location`` (see the module docstring)."""
    if location.startswith("file://"):
        location = urllib.parse.unquote(urllib.parse.urlparse(location).path)
    if "://" not in location:
        p = Path(location).expanduser()
        if p.is_dir():
            return p
    dst = (
        cache_root()
        / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}-{hashlib.sha1(location.encode()).hexdigest()[:12]}"
    )
    if (
        dst / ".complete"
    ).exists():  # already fetched: works offline / after the source moved
        return dst
    if "://" not in location and not Path(location).expanduser().exists():
        raise FileNotFoundError(f"asset pack {name!r}: {location} does not exist")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(dst.with_suffix(".lock")):
        if (dst / ".complete").exists():
            return dst
        tmp = Path(tempfile.mkdtemp(prefix=dst.name + ".", dir=dst.parent))
        try:
            if _is_archive(location):
                arc = _fetch_file(
                    location,
                    dst.parent / (dst.name + ".part" + _suffix(location)),
                    sha256,
                    size,
                )
                _extract(arc, tmp)
                if "://" in location:
                    arc.unlink(missing_ok=True)
            elif location.startswith("s3://"):
                _aws(
                    [
                        "s3",
                        "sync",
                        "--only-show-errors",
                        location.rstrip("/") + "/",
                        str(tmp),
                    ]
                )
            else:
                raise ValueError(
                    f"asset pack {name!r}: {location} is neither an archive nor a directory prefix"
                )
            (tmp / ".complete").write_text(location + "\n")
            if dst.exists():
                shutil.rmtree(dst)
            tmp.rename(dst)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    return dst


def _suffix(loc: str) -> str:
    low = loc.lower()
    return next(s for s in _ARCHIVE_SUFFIXES if low.endswith(s))


def _fetch_file(
    location: str, part: Path, sha256: str | None, size: int | None
) -> Path:
    if "://" not in location:
        src = Path(location).expanduser()
        _verify(src, sha256, size)
        return src
    if location.startswith("s3://"):
        _aws(["s3", "cp", "--only-show-errors", location, str(part)])
    elif location.startswith(("http://", "https://")):
        _http_download(location, part, size)
    else:
        raise ValueError(
            f"unsupported asset location scheme: {location.split('://')[0]}://"
        )
    _verify(part, sha256, size)
    return part


def _http_download(
    url: str, part: Path, size: int | None, chunk: int = 1 << 20
) -> None:
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "abc_sim-assets"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if have and resp.status == 206 else "wb"
        with open(part, mode) as fh:
            shutil.copyfileobj(resp, fh, chunk)


def _verify(path: Path, sha256: str | None, size: int | None) -> None:
    if size is not None and path.stat().st_size != size:
        raise RuntimeError(
            f"{path.name}: size {path.stat().st_size} != expected {size}"
        )
    if sha256:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                h.update(blk)
        if h.hexdigest() != sha256.lower():
            raise RuntimeError(f"{path.name}: sha256 mismatch")


def _extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                if not (dest / m).resolve().is_relative_to(dest):
                    raise RuntimeError(f"unsafe path in {archive.name}: {m}")
            zf.extractall(dest)
        return
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")


def _aws(args: list[str]) -> None:
    if shutil.which("aws") is None:
        raise RuntimeError(
            "s3:// asset sources need the AWS CLI on PATH (or use a local / http(s) source)"
        )
    subprocess.run(["aws", *args], check=True)


@contextlib.contextmanager
def _file_lock(path: Path):
    import fcntl

    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
