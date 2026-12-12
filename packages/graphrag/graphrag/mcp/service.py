# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Workspace, document, index, and query operations behind the MCP tools."""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from graphrag.cli.initialize import initialize_project_at
from graphrag.config.defaults import (
    DEFAULT_COMPLETION_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EXTRACT_MODEL,
)
from graphrag.config.fast_ingest import apply_fast_ingest_to_workspace
from graphrag.mcp.jobs import JobManager
from graphrag.mcp.runners import (
    default_index_runner,
    default_query_runner,
    load_workspace_config,
)

_WORKSPACE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_INDEX_TABLES = (
    "documents",
    "text_units",
    "entities",
    "relationships",
    "communities",
    "community_reports",
)
_QUERY_METHODS = {"local", "global", "drift", "basic"}
_INDEX_METHODS = {"standard", "fast"}

IndexRunner = Callable[..., dict[str, Any]]
QueryRunner = Callable[..., dict[str, Any]]


def default_workspaces_dir() -> Path:
    """Return the directory that holds workspaces.

    ``GRAPHRAG_WORKSPACES_DIR`` overrides the default ``./workspaces``.

    Returns
    -------
    Path
        Absolute workspaces directory. It is created on first use.
    """
    raw = os.environ.get("GRAPHRAG_WORKSPACES_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.cwd() / "workspaces").resolve()


class GraphRagService:
    """Operate on local GraphRAG projects without calling a paid model API."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        index_runner: IndexRunner | None = None,
        query_runner: QueryRunner | None = None,
        jobs: JobManager | None = None,
    ) -> None:
        """Create a service rooted at ``root``.

        Parameters
        ----------
        root : Path | None
            Parent directory for workspaces. Defaults to ``default_workspaces_dir``.
        index_runner : IndexRunner | None
            Replacement for the real indexing pipeline. Tests pass a fake.
        query_runner : QueryRunner | None
            Replacement for the real query pipeline. Tests pass a fake.
        jobs : JobManager | None
            Job table. A new one is created when omitted.
        """
        self.root = (root or default_workspaces_dir()).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_runner = index_runner or default_index_runner
        self._query_runner = query_runner or default_query_runner
        self.jobs = jobs or JobManager()

    def list_workspaces(self) -> list[dict[str, Any]]:
        """List directories that contain ``settings.yaml``."""
        children = [
            child
            for child in sorted(self.root.iterdir())
            if child.is_dir() and (child / "settings.yaml").is_file()
        ]
        return [
            {
                "name": child.name,
                "path": str(child),
                "documents": len(self._list_input_files(child / "input")),
            }
            for child in children
        ]

    def init_workspace(
        self,
        name: str,
        *,
        force: bool = False,
        completion_model: str | None = None,
        embedding_model: str | None = None,
        extract_model: str | None = None,
        fast_ingest: bool = False,
    ) -> dict[str, Any]:
        """Create a workspace with the local model defaults.

        Parameters
        ----------
        name : str
            Workspace slug. Letters, numbers, ``_``, and ``-`` only.
        force : bool
            Overwrite an existing ``settings.yaml`` and prompts.
        completion_model : str | None
            Chat model id written to ``.env``. Defaults to the 14B quant.
        embedding_model : str | None
            Embedding model id written to ``.env``.
        extract_model : str | None
            Extraction model id written to ``.env``. Defaults to the 7B quant.
        fast_ingest : bool
            Write the 80-token chunk preset used with ``method="fast"``.

        Returns
        -------
        dict[str, Any]
            Workspace name and path.
        """
        path = self._workspace_path(name)
        initialize_project_at(
            path=path,
            force=force,
            model=completion_model or DEFAULT_COMPLETION_MODEL,
            embedding_model=embedding_model or DEFAULT_EMBEDDING_MODEL,
            fast_ingest=fast_ingest,
            extract_model=extract_model or DEFAULT_EXTRACT_MODEL,
        )
        return {
            "name": name,
            "path": str(path),
            "created": True,
            "fast_ingest": fast_ingest,
        }

    def add_document(self, workspace: str, name: str, text: str) -> dict[str, Any]:
        """Write a ``.txt`` document into the workspace input folder.

        Parameters
        ----------
        workspace : str
            Existing workspace name.
        name : str
            File stem or ``.txt`` file name. Directory components are rejected.
        text : str
            Document body.

        Returns
        -------
        dict[str, Any]
            The stored file name and size in bytes.
        """
        if text.strip() == "":
            msg = "Document text is empty."
            raise ValueError(msg)
        filename = _document_filename(name)
        input_dir = self._require_workspace(workspace) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        destination = input_dir / filename
        destination.write_text(text, encoding="utf-8")
        return {
            "workspace": workspace,
            "name": filename,
            "bytes": destination.stat().st_size,
        }

    def add_file(self, workspace: str, source: str) -> dict[str, Any]:
        """Copy a ``.txt`` file from an allowed directory into the workspace.

        Parameters
        ----------
        workspace : str
            Existing workspace name.
        source : str
            Path to a ``.txt`` file under the workspaces root or
            ``GRAPHRAG_IMPORT_DIR``.

        Returns
        -------
        dict[str, Any]
            The stored file name and size in bytes.
        """
        allowed = self._importable_file(source)
        filename = _document_filename(allowed.name)
        input_dir = self._require_workspace(workspace) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        destination = input_dir / filename
        shutil.copyfile(allowed, destination)
        return {
            "workspace": workspace,
            "name": filename,
            "bytes": destination.stat().st_size,
        }

    def list_documents(self, workspace: str) -> list[dict[str, Any]]:
        """List files currently in the workspace input folder."""
        input_dir = self._require_workspace(workspace) / "input"
        return self._list_input_files(input_dir)

    def start_index(
        self,
        workspace: str,
        *,
        method: str = "standard",
        update: bool | None = None,
        fast_ingest: bool = False,
    ) -> dict[str, Any]:
        """Start indexing in the background and return the job snapshot.

        Parameters
        ----------
        workspace : str
            Existing workspace name.
        method : str
            ``standard`` (LLM extraction) or ``fast`` (NLP extraction).
            ``fast`` also writes the 80-token chunk preset.
        update : bool | None
            Incremental update when True, full rebuild when False.
            When omitted, an existing index is updated and a new one is built in full.
        fast_ingest : bool
            Write the short-chunk preset and run ``method="fast"``.

        Returns
        -------
        dict[str, Any]
            A queued job. Poll ``get_job`` until ``status`` is ``succeeded``
            or ``failed``.

        Raises
        ------
        ValueError
            If a method is unknown or this workspace already has an index job running.
        """
        normalized = method.strip().lower()
        if fast_ingest:
            normalized = "fast"
        if normalized not in _INDEX_METHODS:
            msg = f"Unknown index method {normalized!r}. Use 'standard' or 'fast'."
            raise ValueError(msg)
        path = self._require_workspace(workspace)
        if normalized == "fast":
            apply_fast_ingest_to_workspace(path)
        if update is None:
            update = bool(self.index_status(workspace)["indexed"])
        active = self.jobs.has_active(workspace, "index")
        if active is not None:
            msg = (
                f"Workspace {workspace} already has an index job running ({active.id})."
            )
            raise ValueError(msg)
        return self.jobs.start(
            workspace=workspace,
            kind="index",
            fn=lambda progress: self._index_runner(
                workspace=path,
                method=normalized,
                update=update,
                progress=progress,
            ),
        )

    def start_query(
        self,
        workspace: str,
        query: str,
        *,
        method: str = "local",
        community_level: int = 2,
        response_type: str = "Multiple Paragraphs",
    ) -> dict[str, Any]:
        """Start a search in the background so a slow local model cannot time out the tool call.

        Parameters
        ----------
        workspace : str
            Existing workspace name.
        query : str
            Natural-language question.
        method : str
            ``local``, ``global``, ``drift``, or ``basic``.
        community_level : int
            Community report level for methods that use it.
        response_type : str
            Free-form answer shape passed to GraphRAG.

        Returns
        -------
        dict[str, Any]
            A queued job. The answer is ``result.response`` when the job succeeds.
        """
        normalized = _query_method(method)
        if query.strip() == "":
            msg = "Query text is empty."
            raise ValueError(msg)
        path = self._require_workspace(workspace)
        return self.jobs.start(
            workspace=workspace,
            kind="query",
            fn=lambda progress: self._query_runner(
                workspace=path,
                query=query,
                method=normalized,
                community_level=community_level,
                response_type=response_type,
                progress=progress,
            ),
        )

    def query(
        self,
        workspace: str,
        query: str,
        *,
        method: str = "local",
        community_level: int = 2,
        response_type: str = "Multiple Paragraphs",
    ) -> dict[str, Any]:
        """Run a search and wait for the answer.

        Prefer ``start_query`` when the local model may take longer than the
        MCP client timeout. Parameters match ``start_query``.

        Returns
        -------
        dict[str, Any]
            ``method`` and ``response``.
        """
        normalized = _query_method(method)
        if query.strip() == "":
            msg = "Query text is empty."
            raise ValueError(msg)
        path = self._require_workspace(workspace)
        return self._query_runner(
            workspace=path,
            query=query,
            method=normalized,
            community_level=community_level,
            response_type=response_type,
            progress=lambda _message: None,
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return one job snapshot.

        Raises
        ------
        KeyError
            If ``job_id`` was never started in this process.
        """
        return self.jobs.get(job_id)

    def list_jobs(self, workspace: str | None = None) -> list[dict[str, Any]]:
        """List jobs started in this process."""
        if workspace is not None:
            self._check_name(workspace)
        return self.jobs.list(workspace)

    def index_status(self, workspace: str) -> dict[str, Any]:
        """Describe ingested files, output tables, and in-process jobs.

        Parameters
        ----------
        workspace : str
            Existing workspace name.

        Returns
        -------
        dict[str, Any]
            Documents, which parquet tables exist, and whether the index looks complete.
        """
        path = self._require_workspace(workspace)
        documents = self.list_documents(workspace)
        try:
            config = load_workspace_config(path)
            output_dir = Path(config.output_storage.base_dir or path / "output")
            config_error = None
        except Exception as exc:  # noqa: BLE001
            output_dir = path / "output"
            config_error = f"{type(exc).__name__}: {exc}"
        tables = {
            name: (output_dir / f"{name}.parquet").is_file() for name in _INDEX_TABLES
        }
        return {
            "workspace": workspace,
            "path": str(path),
            "documents": documents,
            "output_dir": str(output_dir),
            "tables": tables,
            "indexed": all(
                tables[name]
                for name in (
                    "entities",
                    "communities",
                    "community_reports",
                    "text_units",
                )
            ),
            "config_error": config_error,
            "jobs": self.list_jobs(workspace),
        }

    def _require_workspace(self, name: str) -> Path:
        """Return the workspace path or raise if it was not initialized."""
        path = self._workspace_path(name)
        if not (path / "settings.yaml").is_file():
            msg = f"Workspace {name!r} is not initialized."
            raise ValueError(msg)
        return path

    def _workspace_path(self, name: str) -> Path:
        """Resolve a workspace slug to a directory under the service root."""
        self._check_name(name)
        path = (self.root / name).resolve()
        if path.parent != self.root:
            msg = f"Workspace name {name!r} escapes the workspaces directory."
            raise ValueError(msg)
        return path

    def _check_name(self, name: str) -> None:
        """Reject names that are not a single path segment."""
        if not _WORKSPACE_NAME.fullmatch(name):
            msg = (
                f"Workspace name {name!r} is invalid. "
                "Use 1-64 characters: letters, numbers, underscore, or hyphen."
            )
            raise ValueError(msg)

    def _importable_file(self, source: str) -> Path:
        """Resolve ``source`` and reject paths outside the allowed roots."""
        resolved = Path(source).expanduser().resolve()
        if not resolved.is_file():
            msg = f"File not found: {source}"
            raise ValueError(msg)
        if resolved.suffix.lower() != ".txt":
            msg = (
                "Only .txt files can be ingested into a default workspace. Got "
                + resolved.name
            )
            raise ValueError(msg)
        roots = [self.root]
        extra = os.environ.get("GRAPHRAG_IMPORT_DIR")
        if extra:
            roots.append(Path(extra).expanduser().resolve())
        if not any(resolved == root or root in resolved.parents for root in roots):
            msg = "Refusing to read a file outside the workspaces directory and GRAPHRAG_IMPORT_DIR."
            raise ValueError(msg)
        return resolved

    def _list_input_files(self, input_dir: Path) -> list[dict[str, Any]]:
        """List files directly inside ``input_dir``."""
        if not input_dir.is_dir():
            return []
        files = sorted(item for item in input_dir.iterdir() if item.is_file())
        return [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
            }
            for path in files
        ]


def _document_filename(name: str) -> str:
    """Return a safe ``.txt`` file name or raise."""
    base = Path(name).name
    if base != name or base in {"", ".", ".."}:
        msg = f"Document name {name!r} must be a file name, not a path."
        raise ValueError(msg)
    if not base.endswith(".txt"):
        base = f"{base}.txt"
    if not _FILE_NAME.fullmatch(base):
        msg = f"Document name {name!r} contains unsupported characters."
        raise ValueError(msg)
    return base


def _query_method(method: str) -> str:
    """Return a normalized search method or raise."""
    normalized = method.strip().lower()
    if normalized not in _QUERY_METHODS:
        msg = f"Unknown query method {normalized!r}. Use 'local', 'global', 'drift', or 'basic'."
        raise ValueError(msg)
    return normalized
