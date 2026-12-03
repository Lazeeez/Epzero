import importlib.util
import io
from pathlib import Path
import tarfile

import pytest

spec = importlib.util.spec_from_file_location('verify_sdist', Path(__file__).resolve().parents[1] / 'verify_sdist.py')
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def artifact(tmp_path, *, missing=None, extra=None, metadata_version='0.7.0.dev0'):
    path = tmp_path / 'fixture.tar.gz'
    prefix = 'epzero-0.7.0.dev0/'
    with tarfile.open(path, 'w:gz') as archive:
        for name in verifier.REQUIRED:
            if name == missing:
                continue
            content = b'fixture'
            if name == 'pyproject.toml':
                content = b'[project]\nname="epzero"\nversion="0.7.0.dev0"\n'
            elif name == 'PKG-INFO':
                content = f'Metadata-Version: 2.1\nName: epzero\nVersion: {metadata_version}\n'.encode()
            member = tarfile.TarInfo(prefix + name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        if extra is not None:
            archive.addfile(extra, io.BytesIO(b''))
    return path


def test_valid_package_is_extracted_and_existing_output_preserved(tmp_path):
    path, output = artifact(tmp_path), tmp_path / 'extracted'
    report = verifier.verify(path, output, tag='v0.7.0.dev0')
    assert report['status'] == 'passed'
    assert Path(report['source'], 'python/epzero/ingest.py').read_bytes() == b'fixture'
    with pytest.raises(FileExistsError):
        verifier.verify(path, output)


@pytest.mark.parametrize('missing', ['LICENSE', 'python/epzero/ingest.py', 'python/tests/data/collection-released-0.6.0/legacy/vectors.epzero'])
def test_incomplete_source_is_rejected_before_extraction(tmp_path, missing):
    output = tmp_path / 'extracted'
    with pytest.raises(ValueError, match='missing'):
        verifier.verify(artifact(tmp_path, missing=missing), output)
    assert not output.exists()


@pytest.mark.parametrize('name', ['../outside', '/tmp/outside', 'C:/outside', 'epzero-0.7.0.dev0/../../outside',
    'epzero-0.7.0.dev0/build/generated', 'epzero-0.7.0.dev0/python/epzero/ingest.py'])
def test_unsafe_generated_or_duplicate_members_are_rejected(tmp_path, name):
    output = tmp_path / 'extracted'
    with pytest.raises(ValueError):
        verifier.verify(artifact(tmp_path, extra=tarfile.TarInfo(name)), output)
    assert not output.exists()


def test_links_and_metadata_or_tag_mismatch_are_rejected(tmp_path):
    output = tmp_path / 'extracted'
    link = tarfile.TarInfo('epzero-0.7.0.dev0/link')
    link.type, link.linkname = tarfile.SYMTYPE, '/tmp/outside'
    with pytest.raises(ValueError, match='unsafe'):
        verifier.verify(artifact(tmp_path, extra=link), output)
    with pytest.raises(ValueError, match='identity'):
        verifier.verify(artifact(tmp_path, metadata_version='0.6.0'), output)
    with pytest.raises(ValueError, match='release tag'):
        verifier.verify(artifact(tmp_path), output, tag='v0.7.0')
    assert not output.exists()
