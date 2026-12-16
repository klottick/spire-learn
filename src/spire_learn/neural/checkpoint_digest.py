"""The checkpoint directory digest (stdlib only).

``checkpoint_sha256`` is the canonical hash of ``{file name: file SHA-256}`` over a checkpoint directory's files. It
pins S1 (``dc05eaf0…``) and every checkpoint a labelling chunk, full run or receipt records. It moved here from
``scripts/neural/distill_label_entry.py`` (which re-exports it) so that ``epoch_import`` stays stdlib-only.

The digest has two shapes, one helper each, for bytes already read (DISTILL-10X M2):

- ``checkpoint_sha256_from_digests({name: SHA-256}) -> str``: the string, ``content_sha256`` of that map (what an
  actor's ``expected_checkpoint_sha256`` and a receipt's ``target_checkpoint_sha256`` hold);
- ``checkpoint_sha256_of({name: bytes}) -> dict``: the mapping ``{"sha256": <that string>, "files": {name: SHA-256}}``
  (what ``provenance.checkpoint`` holds).

On the same directory ``checkpoint_sha256_of`` equals ``checkpoint_sha256(path)`` and ``checkpoint_sha256_from_digests``
equals its ``"sha256"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from spire_learn.neural.scenario_support import content_sha256


def file_sha256(path: Path) -> str:
    """The SHA-256 of one file's bytes, read in 1 MiB blocks."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_sha256(path: Path) -> dict:
    """Every file of a checkpoint directory and the hash of that listing."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"mixed checkpoint {path} is not a checkpoint directory")
    files = {child.name: file_sha256(child) for child in sorted(path.iterdir()) if child.is_file()}
    return {"sha256": checkpoint_sha256_from_digests(files), "files": files}


def checkpoint_sha256_from_digests(digests: Mapping[str, str]) -> str:
    """The checkpoint digest string of ``{file name: file SHA-256}``."""
    return content_sha256(dict(digests))


def checkpoint_sha256_of(files: Mapping[str, bytes]) -> dict:
    """The checkpoint digest mapping ``{"sha256", "files"}`` of ``{file name: file bytes}`` already read."""
    digests = {name: sha256(files[name]).hexdigest() for name in sorted(files)}
    return {"sha256": checkpoint_sha256_from_digests(digests), "files": digests}


__all__ = ["checkpoint_sha256", "checkpoint_sha256_from_digests", "checkpoint_sha256_of", "file_sha256"]
