# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""CLI entry point for the GraphRAG MCP server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from graphrag.mcp.server import serve


def main() -> None:
    """Parse CLI flags and serve MCP until interrupted.

    Environment variables ``GRAPHRAG_MCP_TRANSPORT``, ``GRAPHRAG_MCP_HOST``,
    ``GRAPHRAG_MCP_PORT``, and ``GRAPHRAG_WORKSPACES_DIR`` supply defaults.
    """
    parser = argparse.ArgumentParser(description="Serve local GraphRAG over MCP.")
    parser.add_argument(
        "--transport",
        default=os.environ.get("GRAPHRAG_MCP_TRANSPORT", "stdio"),
        choices=["stdio", "sse", "streamable-http"],
        help="stdio for a local agent process; streamable-http or sse for Docker.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GRAPHRAG_MCP_HOST", "127.0.0.1"),
        help="Bind address for HTTP transports.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRAPHRAG_MCP_PORT", "8000")),
        help="Bind port for HTTP transports.",
    )
    parser.add_argument(
        "--workspaces",
        default=os.environ.get("GRAPHRAG_WORKSPACES_DIR"),
        help="Directory that holds GraphRAG workspaces.",
    )
    args = parser.parse_args()
    workspaces = Path(args.workspaces) if args.workspaces else None
    serve(
        transport=args.transport, host=args.host, port=args.port, workspaces=workspaces
    )


if __name__ == "__main__":
    main()
