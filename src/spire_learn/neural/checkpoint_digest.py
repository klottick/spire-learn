"""The checkpoint directory digest (stdlib only).

``checkpoint_sha256`` is the canonical hash of ``{file name: file SHA-256}`` over a checkpoint directory's files. It
pins S1 (``dc05eaf0…``) and every checkpoint a labelling chunk, full run or receipt records. It moved here from
``scripts/neural/distill_label_entry.py`` (which re-exports it) so that ``epoch_import`` stays stdlib-only.
"""

from __future__ import annotations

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
    return {"sha256": content_sha256(files), "files": files}


__all__ = ["checkpoint_sha256", "file_sha256"]
