"""Validate and extract an epzero source distribution into a new directory (Python 3.11+)."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tomllib


REQUIRED = (
    'CMakeLists.txt', 'pyproject.toml', 'PKG-INFO', 'LICENSE', 'python/README.md',
    'include/epzero/hnsw.h', 'include/epzero/parallel.h', 'include/epzero/text.h',
    'include/epzero/sparse.h', 'include/epzero/multivector.h', 'include/epzero/binary.h', 'include/epzero/gpu.h',
    'src/hnsw.cpp', 'src/text.cpp', 'src/sparse.cpp', 'src/multivector.cpp', 'src/binary.cpp',
    'src/gpu_cuda.cu', 'src/gpu_stub.cpp', 'src/distance_neon_dotprod.cpp',
    'python/epzero_py.cpp', 'python/epzero/__init__.py', 'python/epzero/ir.py', 'python/epzero/server.py',
    'python/epzero/collection_cli.py', 'python/epzero/collection_ids.py',
    'python/epzero/sharded.py', 'python/epzero/shard_cli.py',
    'python/tests/test_sharded.py', 'python/tests/test_concurrent_storage.py',
    'python/epzero/snapshots.py', 'python/epzero/ingest.py',
    'python/tests/test_durable_collection.py', 'python/tests/test_storage_reclamation.py', 'python/tests/test_ingest.py',
    'python/tests/data/collection-released-0.6.0/legacy/vectors.epzero',
    'python/tests/data/collection-released-0.6.0/legacy/text.epzero',
    'python/tests/data/collection-released-0.6.0/legacy/ids.json',
    'python/tests/data/collection-released-0.6.0/provenance.json',
)


def verify(artifact, output, *, tag=None):
    artifact, output = Path(artifact), Path(output)
    if output.exists():
        raise FileExistsError(output)
    with tarfile.open(artifact, 'r:gz') as archive:
        members = archive.getmembers()
        names = {}
        for item in members:
            path = PurePosixPath(item.name)
            if (not path.parts or path.is_absolute() or '..' in path.parts or '\\' in item.name
                    or ':' in item.name or not (item.isfile() or item.isdir())):
                raise ValueError('unsafe source-distribution member: ' + item.name)
            name = path.as_posix()
            if name in names:
                raise ValueError('duplicate source-distribution member: ' + name)
            if any(p in ('build', '__pycache__', '.git', '.pytest_cache') for p in path.parts):
                raise ValueError('generated/private content in source distribution: ' + name)
            names[name] = item
        roots = {PurePosixPath(name).parts[0] for name in names}
        if len(roots) != 1:
            raise ValueError('source distribution must have one root')
        prefix = next(iter(roots))
        for name in REQUIRED:
            item = names.get(prefix + '/' + name)
            if item is None or not item.isfile():
                raise ValueError('missing source-distribution component: ' + name)
        metadata = BytesParser().parsebytes(archive.extractfile(prefix + '/PKG-INFO').read())
        project = tomllib.loads(archive.extractfile(prefix + '/pyproject.toml').read().decode())['project']
        version = project['version']
        if project['name'] != 'epzero' or metadata['Name'] != 'epzero' or metadata['Version'] != version or prefix != 'epzero-' + version:
            raise ValueError('inconsistent source-distribution identity')
        if tag is not None and tag != 'v' + version:
            raise ValueError('release tag does not match package version')
        output.mkdir(parents=True, exist_ok=False)
        # Every member was checked above: only directories and regular files, no path traversal
        # or links. Copy bytes explicitly, without trusting archived owner/mode attributes.
        for name, item in names.items():
            destination = output.joinpath(*PurePosixPath(name).parts)
            if item.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as source, destination.open('xb') as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
    with artifact.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'status': 'passed', 'name': 'epzero', 'version': version, 'members': len(members),
            'artifact_sha256': checksum, 'source': str((output / prefix).resolve()),
            'scope': 'archive completeness and identity only; build and runtime tests are separate'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tag', help='optional release tag which must match package version')
    args = parser.parse_args()
    print(json.dumps(verify(args.artifact, args.output, tag=args.tag), indent=2))
