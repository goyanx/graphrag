# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Fast-ingest preset: short chunks for the NLP indexing method.

``--method fast`` builds the graph from noun-phrase co-occurrence. Chunks of
about 80 tokens keep those phrases in the same window without the 1,200-token
blocks used for LLM extraction.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from graphrag.config.defaults import FAST_INGEST_CHUNK_OVERLAP, FAST_INGEST_CHUNK_SIZE

if TYPE_CHECKING:
    from pathlib import Path

_CHUNK_SIZE_OVERLAP = re.compile(r"(?m)^  size: \d+\n  overlap: \d+\n")


def apply_fast_ingest_text(settings: str) -> str:
    """Return ``settings`` with the fast-ingest chunk size and overlap.

    Parameters
    ----------
    settings : str
        Contents of a ``settings.yaml`` produced by ``graphrag init``.

    Returns
    -------
    str
        The same document with ``chunking.size`` and ``chunking.overlap`` replaced.

    Raises
    ------
    ValueError
        If the chunking size block is not in the generated shape.
    """
    replacement = (
        f"  size: {FAST_INGEST_CHUNK_SIZE}\n  overlap: {FAST_INGEST_CHUNK_OVERLAP}\n"
    )
    updated, count = _CHUNK_SIZE_OVERLAP.subn(replacement, settings, count=1)
    if count != 1:
        msg = "Could not find the chunking size block to apply the fast-ingest preset."
        raise ValueError(msg)
    return updated


def apply_fast_ingest_to_workspace(root: Path) -> None:
    """Rewrite ``settings.yaml`` in ``root`` to the fast-ingest chunk preset.

    Parameters
    ----------
    root : Path
        Project directory that contains ``settings.yaml``.
    """
    path = root / "settings.yaml"
    path.write_text(
        apply_fast_ingest_text(path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
