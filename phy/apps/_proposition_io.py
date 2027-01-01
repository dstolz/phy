"""Filesystem boundary for merge-proposition input and review decisions."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CURATION_FILENAME = 'curation.json'
REVIEW_FILENAME = 'curation_review.json'


class PropositionSourceChangedError(RuntimeError):
    """Raised when producer-owned proposition input changed during curation."""


@dataclass(frozen=True)
class PropositionDocuments:
    curation: Mapping | None
    curation_sha256: str | None
    review: Mapping | None


def file_sha256(path):
    """Return a SHA-256 digest of the exact bytes at *path*."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_mapping(path, *, missing_ok=False):
    """Read one JSON object, optionally treating a missing file as absent."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    return _parse_json_mapping(data, path)


def _parse_json_mapping(data, path):
    """The JSON object that DATA, the bytes read from *path*, holds."""
    try:
        value = json.loads(data.decode('utf8'))
    except json.JSONDecodeError as e:
        raise ValueError(f'Invalid JSON in {path.name}: {e.msg}.') from e
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must contain a JSON object.')
    return value


def load_proposition_documents(dataset_dir):
    """Load optional dataset-local proposition input and review sidecar."""
    dataset_dir = Path(dataset_dir)
    curation_path = dataset_dir / CURATION_FILENAME
    # One read: the digest kept is that of the very bytes the propositions come from.
    try:
        data = curation_path.read_bytes()
    except FileNotFoundError:
        curation = digest = None
    else:
        curation = _parse_json_mapping(data, curation_path)
        digest = hashlib.sha256(data).hexdigest()
    review = read_json_mapping(dataset_dir / REVIEW_FILENAME, missing_ok=True)
    return PropositionDocuments(curation, digest, review)


def write_json_atomic(path, mapping):
    """Durably replace *path* with a deterministic JSON representation."""
    if not isinstance(mapping, Mapping):
        raise TypeError('Atomic JSON output must be a mapping.')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f'.{path.name}.{secrets.token_hex(8)}.tmp')
    # `tempfile.mkstemp()` would create a file that only its owner can read, and the other users
    # of a shared dataset could no longer open it. `open()` follows the umask.
    stream = temporary_path.open('x', encoding='utf8')
    try:
        with stream:
            json.dump(mapping, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != 'nt' and path.exists():
            shutil.copymode(path, temporary_path)
        os.replace(temporary_path, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:  # pragma: no cover - platform/filesystem dependent
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_review_document(dataset_dir, mapping, *, expected_curation_sha256=None):
    """Write the review sidecar unless its producer input changed meanwhile."""
    dataset_dir = Path(dataset_dir)
    source_path = dataset_dir / CURATION_FILENAME
    if expected_curation_sha256 is not None:
        try:
            current = file_sha256(source_path)
        except FileNotFoundError as e:
            raise PropositionSourceChangedError(
                f'{CURATION_FILENAME} disappeared after it was loaded.'
            ) from e
        if current != expected_curation_sha256:
            raise PropositionSourceChangedError(
                f'{CURATION_FILENAME} changed after it was loaded; review state was not written.'
            )
    write_json_atomic(dataset_dir / REVIEW_FILENAME, mapping)
