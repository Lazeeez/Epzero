"""Freeze build inputs from two pinned Git commits into a private Slurm transfer bundle."""

import argparse
import gzip
import hashlib
import json
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
import tomllib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ["engine/CMakeLists.txt", "engine/LICENSE", "engine/pyproject.toml", "engine/src",
          "engine/include", "engine/tools", "engine/python/epzero_py.cpp", "engine/python/README.md",
          "engine/python/epzero"]


def git(root, *args):
    return subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}", "-C", root, *args])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


RELEASE = {
    "oss": ("551c078e4de4c568562970bd0dbdadecd50808c4", "epzero", "1.3.0"),
    "pro": ("5a237b6ad09e83fc3adeb27672f0b8485cf738b7", "epzero-pro", "1.4.0"),
}


def packed(output, files):
    # Normalize all tar and gzip metadata so retries resolve to the same campaign.
    with output.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for name, data in sorted(files.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def source(root, output, edition):
    commit, name, version = RELEASE[edition]
    data = git(root, "-c", "core.autocrlf=false", "archive", commit, "--", *ENGINE)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        files = {}
        for entry in archive:
            if entry.isdir():
                continue
            if not entry.isfile() or not entry.name.startswith("engine/") or ".." in Path(entry.name).parts:
                raise ValueError(f"unexpected source member {entry.name}")
            files[entry.name] = archive.extractfile(entry).read()
    project = tomllib.loads(files["engine/pyproject.toml"].decode())["project"]
    if (project["name"], project["version"]) != (name, version):
        raise ValueError("source version does not match the release")
    packed(output, files)
    return {"distribution": name, "version": version, "commit": commit,
            "source_changes": [], "archive_sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pro", type=Path, default=ROOT.parent / "Epzero-Pro")
    parser.add_argument("--out", type=Path, default=ROOT / "build/paired-oss130-pro140.tar.gz")
    args = parser.parse_args()
    pro = args.pro.resolve()
    # Keep proprietary inputs outside tracked source paths.
    if not args.out.resolve().is_relative_to((ROOT / "build").resolve()):
        raise ValueError("private packet output must be under build/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        editions = {edition: source(root, stage / f"{edition}.tar.gz", edition)
                    for edition, root in [("oss", ROOT), ("pro", pro)]}
        (stage / "compete.py").write_bytes(git(pro, "show", RELEASE["pro"][0] + ":bench/compete.py"))
        for name in ("paired.py", "report.py", "prepare.sh", "run.sbatch"):
            (stage / name).write_bytes((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
        (stage / "sources.json").write_bytes(json.dumps(editions, indent=2).encode())
        checks = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(stage.iterdir()))
        (stage / "SHA256SUMS").write_bytes(checks.encode())
        packed(args.out, {path.name: path.read_bytes() for path in stage.iterdir()})
    print(args.out, digest(args.out))
    print(json.dumps(editions, indent=2))


if __name__ == "__main__":
    main()
