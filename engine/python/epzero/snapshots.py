"""Cooperating-process locks and explicit retention for collection snapshots."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat

from .collection_ids import unique_object

GENERATION = re.compile(r"generation-[0-9a-f]{32}")
COMPONENTS = {"vectors.epzero", "text.epzero", "metadata.epzero", "ids.json",
              "sparse.epzero", "multivector.epzero", "binary.epzero", "batches.json"}  # every file _save_snapshot writes


def _is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


@contextmanager
def folder_lock(folder, *, write=False, create=False):
    """OS locks release on process exit; the lock file itself must never be removed.

    Read-only access works when a lock file already exists. Legacy writable folders acquire
    one on first use. On Windows, the CRT bounds lock-acquisition retries to roughly 10 seconds.
    POSIX readers share a lock; Windows CRT locking serializes readers as well as writers.
    Locks coordinate this library's processes, not old readers or external filesystem tools.
    """
    folder = Path(folder)
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".collection.lock"
    if lock.is_symlink() or (lock.exists() and _is_link(lock)):
        raise ValueError("collection lock must not be a symlink or reparse point")
    # O_EXCL distinguishes initialization without truncating an existing lock inode.
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except FileExistsError:
        fd = os.open(lock, os.O_RDWR if write else os.O_RDONLY)
    else:
        os.write(fd, b"\0")
    os.lseek(fd, 0, os.SEEK_SET)
    with os.fdopen(fd, "rb", buffering=0) as stream:
        if os.name == "nt":
            import msvcrt
            mode = msvcrt.LK_LOCK if write else msvcrt.LK_RLCK
            msvcrt.locking(stream.fileno(), mode, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def acquire_exclusive_lock(folder, *, create=True):
    """Non-blocking process-level exclusive lock for a long-lived durable Collection handle.

    Returns an open stream holding the lock; release it with release_exclusive_lock(stream).
    Raises RuntimeError immediately if another writer already holds the lock.
    """
    folder = Path(folder)
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".collection.lock"
    if lock.is_symlink() or (lock.exists() and _is_link(lock)):
        raise ValueError("collection lock must not be a symlink or reparse point")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except FileExistsError:
        fd = os.open(lock, os.O_RDWR)
    else:
        os.write(fd, b"\0")
    os.lseek(fd, 0, os.SEEK_SET)
    stream = os.fdopen(fd, "rb", buffering=0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise RuntimeError(f"durable collection is already open in another writer: {folder}") from exc
    return stream


def release_exclusive_lock(stream) -> None:
    if stream is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def manifest(folder):
    with (Path(folder) / "collection.json").open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique_object)
    if (not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] not in (1, 2)
            or not isinstance(value.get("generation"), str) or not GENERATION.fullmatch(value["generation"])
            or type(value.get("text")) is not bool):
        raise ValueError("invalid collection manifest")
    return value


def check_components(root, committed):
    current = Path(root) / committed["generation"]
    if not current.is_dir() or _is_link(current):
        raise ValueError("committed generation must be a regular directory")
    required = {"vectors.epzero", "ids.json"}
    for name in ("text", "sparse", "multivector", "binary", "metadata"):
        if type(committed.get(name, False)) is not bool:
            raise ValueError("invalid snapshot component flag")
        if committed.get(name):
            required.add(name + ".epzero")
    if "batch_ledger" in committed:
        ref = committed["batch_ledger"]
        if not isinstance(ref, dict) or ref.get("file") != "batches.json":
            raise ValueError("invalid snapshot ledger reference")
        required.add("batches.json")
    for name in required:
        path = current / name
        # Preserve the Collection.load exception for a missing document map.
        if name == "ids.json" and not path.exists() and not _is_link(path):
            raise FileNotFoundError(path)
        if not path.is_file() or _is_link(path):
            raise ValueError("committed snapshot is incomplete or contains a link")

def _inventory(folder):
    root = Path(folder).resolve(strict=True)
    committed = manifest(root)
    try:
        check_components(root, committed)
    except FileNotFoundError as exc:
        raise ValueError("committed snapshot is incomplete") from exc
    entries = []
    for path in root.iterdir():
        if not GENERATION.fullmatch(path.name):
            continue
        if _is_link(path) or not path.is_dir():
            raise ValueError("generation must be a regular directory")
        children = list(path.iterdir())
        if any(child.name not in COMPONENTS or _is_link(child) or not child.is_file() for child in children):
            raise ValueError(f"unexpected content in generation: {path.name}")
        entries.append({"generation": path.name, "committed": path.name == committed["generation"],
                        "bytes": sum(child.stat().st_size for child in children),
                        "modified_ns": path.stat().st_mtime_ns,
                        "components": sorted(child.name for child in children)})
    return sorted(entries, key=lambda e: (e["modified_ns"], e["generation"]), reverse=True)


def inventory(folder):
    """List owned generation directories and their disk usage, under a folder read lock."""
    with folder_lock(folder):
        return _inventory(folder)


def prune(folder, *, keep=2, dry_run=True):
    """Keep the committed generation and the newest `keep-1` unreferenced generations.

    Unreferenced generations may be unpublished/incomplete; this is not a commit history.
    Legacy files and temporary manifests are untouched. Requires cooperating manifest-aware
    readers/writers; external tools and older library versions do not participate in locking.
    A failure may partially remove an unreferenced generation, but never the committed one.
    """
    if type(keep) is not int or keep < 1 or type(dry_run) is not bool:
        raise ValueError("keep must be a positive integer and dry_run must be boolean")
    with folder_lock(folder, write=True):
        entries = _inventory(folder)  # Validate every target before removing any file.
        candidates = [entry for entry in entries if not entry["committed"]][keep - 1:]
        result = {"dry_run": dry_run, "generations": [entry["generation"] for entry in candidates],
                  "bytes": sum(entry["bytes"] for entry in candidates)}
        if not dry_run:
            root = Path(folder).resolve(strict=True)
            for entry in candidates:
                path = root / entry["generation"]
                if path.resolve(strict=True).parent != root or _is_link(path):
                    raise ValueError("generation escaped the snapshot folder")
                for name in entry["components"]:
                    (path / name).unlink()
                path.rmdir()
            if os.name != "nt":
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        return result
