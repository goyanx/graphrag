# Local GraphRAG image: the Python package plus the MCP server.
# The model server is a separate compose service (ollama). This image does not
# call api.openai.com. Model weights live in the ollama volume, not here.

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRAPHRAG_LOCAL_ONLY=true \
    GRAPHRAG_API_KEY=ollama \
    GRAPHRAG_API_BASE=http://ollama:11434/v1 \
    GRAPHRAG_COMPLETION_MODEL=qwen2.5:14b-instruct-q4_K_M \
    GRAPHRAG_EMBEDDING_MODEL=nomic-embed-text \
    OPENAI_API_KEY=ollama \
    OPENAI_API_BASE=http://ollama:11434/v1 \
    OPENAI_BASE_URL=http://ollama:11434/v1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /usr/local/bin/

WORKDIR /opt/graphrag
COPY pyproject.toml uv.lock ./
COPY packages ./packages
COPY scripts ./scripts

# The index in pyproject.toml is the only package source. Do not point this
# build at public PyPI.
RUN uv sync --frozen --all-packages --no-dev --no-editable

ENV PATH="/opt/graphrag/.venv/bin:${PATH}" \
    GRAPHRAG_WORKSPACES_DIR=/data/workspaces \
    GRAPHRAG_IMPORT_DIR=/data/import

RUN mkdir -p /data/workspaces /data/import
WORKDIR /data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

ENTRYPOINT ["graphrag-mcp"]
CMD ["--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8000"]
