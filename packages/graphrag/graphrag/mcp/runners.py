# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Default index and query runners used by the MCP service.

GraphRAG resolves relative paths, including prompt files, against the process
working directory. These runners hold a process-wide lock and ``chdir`` into
the workspace for the duration of the call, then restore the previous
directory. A second job waits. That matches a single local GPU, which should
not run two indexes at once anyway.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from graphrag.config.enums import IndexingMethod
from graphrag.config.load_config import load_config

if TYPE_CHECKING:
    from graphrag.config.models.graph_rag_config import GraphRagConfig

logger = logging.getLogger(__name__)

_cwd_lock = threading.RLock()
ProgressFn = Callable[[str], None]

_INDEX_METHODS = {
    "standard": IndexingMethod.Standard,
    "fast": IndexingMethod.Fast,
}


def load_workspace_config(workspace: Path) -> GraphRagConfig:
    """Load ``settings.yaml`` with paths resolved inside ``workspace``.

    Parameters
    ----------
    workspace : Path
        Directory that contains ``settings.yaml``.

    Returns
    -------
    GraphRagConfig
        The loaded configuration. Storage paths are absolute.
    """
    workspace = workspace.resolve()
    with _cwd_lock:
        previous = Path.cwd()
        try:
            os.chdir(workspace)
            return load_config(workspace)
        finally:
            os.chdir(previous)


def default_index_runner(
    *,
    workspace: Path,
    method: str,
    update: bool,
    progress: ProgressFn,
) -> dict[str, Any]:
    """Run a full or incremental index and return per-workflow status.

    Parameters
    ----------
    workspace : Path
        Project root created by ``graphrag init``.
    method : str
        ``standard`` (LLM graph extraction) or ``fast`` (NLP graph extraction).
    update : bool
        When True, run the incremental update pipeline.
    progress : ProgressFn
        Receives short status strings while the pipeline runs.

    Returns
    -------
    dict[str, Any]
        ``method``, ``update``, and a ``workflows`` list.

    Raises
    ------
    RuntimeError
        If any workflow finishes with an error.
    ValueError
        If ``method`` is not ``standard`` or ``fast``.
    """
    import graphrag.api as api

    if method not in _INDEX_METHODS:
        msg = f"Unknown index method {method!r}. Use 'standard' or 'fast'."
        raise ValueError(msg)

    workspace = workspace.resolve()
    with _cwd_lock:
        previous = Path.cwd()
        try:
            os.chdir(workspace)
            progress("loading configuration")
            config = load_config(workspace)
            label = f"{method} update" if update else method
            progress(f"running {label} index")
            results = asyncio.run(
                api.build_index(
                    config=config,
                    method=_INDEX_METHODS[method],
                    is_update_run=update,
                    verbose=False,
                )
            )
        finally:
            os.chdir(previous)

    workflows = [
        {
            "workflow": item.workflow,
            "error": None
            if item.error is None
            else f"{type(item.error).__name__}: {item.error}",
        }
        for item in results
    ]
    failed = [item for item in workflows if item["error"]]
    if failed:
        msg = "Indexing finished with workflow errors: " + "; ".join(
            f"{item['workflow']}: {item['error']}" for item in failed
        )
        raise RuntimeError(msg)
    progress(f"completed {len(workflows)} workflows")
    return {"method": method, "update": update, "workflows": workflows}


def default_query_runner(
    *,
    workspace: Path,
    query: str,
    method: str,
    community_level: int,
    response_type: str,
    progress: ProgressFn,
) -> dict[str, Any]:
    """Run one search and return the response text.

    Parameters
    ----------
    workspace : Path
        Project root that already has an index under ``output``.
    query : str
        Natural-language question.
    method : str
        ``local``, ``global``, ``drift``, or ``basic``.
    community_level : int
        Community hierarchy level for methods that use reports.
    response_type : str
        Free-form description of the answer shape, passed through to GraphRAG.
    progress : ProgressFn
        Receives short status strings.

    Returns
    -------
    dict[str, Any]
        ``method`` and ``response``.

    Raises
    ------
    ValueError
        If ``method`` is not one of the four search methods.
    """
    import graphrag.api as api
    from graphrag.cli.query import _resolve_output_files

    normalized = method.strip().lower()
    workspace = workspace.resolve()
    progress(f"running {normalized} search")
    with _cwd_lock:
        previous = Path.cwd()
        try:
            os.chdir(workspace)
            config = load_config(workspace)
            response = _run_query(
                api=api,
                resolve=_resolve_output_files,
                config=config,
                query=query,
                method=normalized,
                community_level=community_level,
                response_type=response_type,
            )
        finally:
            os.chdir(previous)
    progress("search complete")
    return {"method": normalized, "response": _as_text(response)}


def _run_query(
    *,
    api: Any,
    resolve: Callable[..., dict[str, Any]],
    config: GraphRagConfig,
    query: str,
    method: str,
    community_level: int,
    response_type: str,
) -> Any:
    """Dispatch one non-streaming search. The caller owns the working directory."""
    if method == "global":
        frames = resolve(
            config=config,
            output_list=["entities", "communities", "community_reports"],
            optional_list=[],
        )
        response, _context = asyncio.run(
            api.global_search(
                config=config,
                entities=frames["entities"],
                communities=frames["communities"],
                community_reports=frames["community_reports"],
                community_level=community_level,
                dynamic_community_selection=False,
                response_type=response_type,
                query=query,
                verbose=False,
            )
        )
        return response
    if method == "local":
        frames = resolve(
            config=config,
            output_list=[
                "communities",
                "community_reports",
                "text_units",
                "relationships",
                "entities",
            ],
            optional_list=["covariates"],
        )
        response, _context = asyncio.run(
            api.local_search(
                config=config,
                entities=frames["entities"],
                communities=frames["communities"],
                community_reports=frames["community_reports"],
                text_units=frames["text_units"],
                relationships=frames["relationships"],
                covariates=frames["covariates"],
                community_level=community_level,
                response_type=response_type,
                query=query,
                verbose=False,
            )
        )
        return response
    if method == "drift":
        frames = resolve(
            config=config,
            output_list=[
                "communities",
                "community_reports",
                "text_units",
                "relationships",
                "entities",
            ],
        )
        response, _context = asyncio.run(
            api.drift_search(
                config=config,
                entities=frames["entities"],
                communities=frames["communities"],
                community_reports=frames["community_reports"],
                text_units=frames["text_units"],
                relationships=frames["relationships"],
                community_level=community_level,
                response_type=response_type,
                query=query,
                verbose=False,
            )
        )
        return response
    if method == "basic":
        frames = resolve(config=config, output_list=["text_units"])
        response, _context = asyncio.run(
            api.basic_search(
                config=config,
                text_units=frames["text_units"],
                response_type=response_type,
                query=query,
                verbose=False,
            )
        )
        return response
    msg = (
        f"Unknown query method {method!r}. Use 'local', 'global', 'drift', or 'basic'."
    )
    raise ValueError(msg)


def _as_text(response: Any) -> str:
    """Coerce a search response to text."""
    if isinstance(response, str):
        return response
    import json

    return json.dumps(response, default=str)
