# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Model Context Protocol server for a local GraphRAG stack.

Transports:
- ``stdio`` for a coding agent that launches this process
- ``streamable-http`` at ``/mcp`` for Docker and remote clients
- ``sse`` at ``/sse`` for clients that still use the older HTTP transport

``GET /health`` is a plain readiness check and is not an MCP method.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse, Response

from graphrag.mcp.service import GraphRagService

if TYPE_CHECKING:
    from pathlib import Path

    from starlette.requests import Request

ToolFn = Callable[..., str]


def build_server(
    service: GraphRagService | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> FastMCP:
    """Create a FastMCP server bound to ``service``.

    Parameters
    ----------
    service : GraphRagService | None
        Workspace service. A default service is created when omitted.
    host : str
        Bind address for HTTP transports. Stdio ignores this.
    port : int
        Bind port for HTTP transports.

    Returns
    -------
    FastMCP
        Server with the GraphRAG tools registered.
    """
    graph = service or GraphRagService()
    server = FastMCP(
        "graphrag",
        instructions=(
            "Local GraphRAG tools. Workspaces use an OpenAI-compatible server such as "
            "Ollama. GRAPHRAG_LOCAL_ONLY defaults to true and rejects commercial APIs "
            "such as api.openai.com. Indexing and long queries return a job id; poll get_job."
        ),
        host=host,
        port=port,
        json_response=True,
        stateless_http=True,
    )

    def tool(fn: ToolFn) -> ToolFn:
        return server.tool(structured_output=False)(fn)

    @tool
    def list_workspaces() -> str:
        """List GraphRAG workspaces and how many input documents each has."""
        return _dump(graph.list_workspaces())

    @tool
    def init_workspace(
        name: str,
        force: bool = False,
        completion_model: str | None = None,
        embedding_model: str | None = None,
        extract_model: str | None = None,
        fast_ingest: bool = False,
    ) -> str:
        """Create a workspace with local model defaults and a placeholder API key.

        name is a slug (letters, numbers, underscore, hyphen). completion_model is
        the query model (14B by default). extract_model is the faster extraction
        model (7B by default). fast_ingest=true writes 80-token chunks for method fast.
        """
        return _dump(
            graph.init_workspace(
                name,
                force=force,
                completion_model=completion_model,
                embedding_model=embedding_model,
                extract_model=extract_model,
                fast_ingest=fast_ingest,
            )
        )

    @tool
    def add_document(workspace: str, name: str, text: str) -> str:
        """Add a text document to a workspace. name is a file name, saved as .txt."""
        return _dump(graph.add_document(workspace, name, text))

    @tool
    def add_file(workspace: str, source: str) -> str:
        """Copy a .txt file into a workspace from the workspaces dir or GRAPHRAG_IMPORT_DIR."""
        return _dump(graph.add_file(workspace, source))

    @tool
    def list_documents(workspace: str) -> str:
        """List ingested files for a workspace."""
        return _dump(graph.list_documents(workspace))

    @tool
    def start_index(
        workspace: str,
        method: str = "standard",
        update: bool | None = None,
        fast_ingest: bool = False,
    ) -> str:
        """Start indexing in the background.

        method is "standard" (LLM extraction) or "fast" (NLP extraction with
        80-token chunks). fast_ingest=true selects method fast.
        Omit update to rebuild when no index exists and to incrementally update
        when one does. update=false forces a full rebuild.
        Returns a job. Poll get_job; do not wait inside this call.
        """
        return _dump(
            graph.start_index(
                workspace, method=method, update=update, fast_ingest=fast_ingest
            )
        )

    @tool
    def start_query(
        workspace: str,
        query: str,
        method: str = "local",
        community_level: int = 2,
        response_type: str = "Multiple Paragraphs",
    ) -> str:
        """Start a search in the background. method is local, global, drift, or basic.

        Poll get_job. The answer is result.response when status is succeeded.
        Use this when a local model may exceed the client timeout.
        """
        return _dump(
            graph.start_query(
                workspace,
                query,
                method=method,
                community_level=community_level,
                response_type=response_type,
            )
        )

    @tool
    def query(
        workspace: str,
        query: str,
        method: str = "local",
        community_level: int = 2,
        response_type: str = "Multiple Paragraphs",
    ) -> str:
        """Run local, global, drift, or basic search and wait for the answer.

        Use start_query instead when the local model is slow.
        """
        return _dump(
            graph.query(
                workspace,
                query,
                method=method,
                community_level=community_level,
                response_type=response_type,
            )
        )

    @tool
    def get_job(job_id: str) -> str:
        """Return status, progress, error, and result for a background job."""
        return _dump(graph.get_job(job_id))

    @tool
    def list_jobs(workspace: str | None = None) -> str:
        """List background jobs in this server process, newest first."""
        return _dump(graph.list_jobs(workspace))

    @tool
    def index_status(workspace: str) -> str:
        """Show ingested documents, output tables, and whether an index is present."""
        return _dump(graph.index_status(workspace))

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> Response:  # noqa: RUF029
        """Report that the HTTP process is up. Does not call a model."""
        return JSONResponse({"status": "ok"})

    return server


def serve(
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    workspaces: Path | None = None,
) -> None:
    """Run the MCP server until the process is stopped.

    Parameters
    ----------
    transport : str
        ``stdio``, ``sse``, or ``streamable-http``.
    host : str
        Bind address for HTTP transports.
    port : int
        Bind port for HTTP transports.
    workspaces : Path | None
        Parent directory for workspaces.
    """
    if transport not in {"stdio", "sse", "streamable-http"}:
        msg = f"Unknown MCP transport {transport!r}."
        raise ValueError(msg)
    service = GraphRagService(workspaces)
    server = build_server(service, host=host, port=port)
    server.run(transport=transport)  # type: ignore[arg-type]


def _dump(payload: Any) -> str:
    """Serialize a tool payload."""
    return json.dumps(payload)
