# Local GraphRAG

This fork runs GraphRAG on open-source models served by [Ollama](https://ollama.com/). The generated project does not contain an OpenAI model name, and `GRAPHRAG_LOCAL_ONLY` defaults to `true`, so a missing or commercial `api_base` fails before any HTTP call.

The defaults target a machine with **two 12 GB GPUs (24 GB total)** and **128 GB of system RAM**, including Windows Docker Desktop with the WSL2 backend.

## Why these models

| Role | Default | Approx. size | Where it runs |
| --- | --- | --- | --- |
| Chat | `qwen2.5:14b-instruct-q4_K_M` | 9 GB GGUF | One 12 GB GPU |
| Embeddings | `nomic-embed-text` | 275 MB, 768 dimensions | The other GPU, or CPU |

Qwen2.5 14B Instruct at Q4_K_M is small enough to stay on a single 12 GB card. Q8 KV cache for this model is on the order of 100 KB per token, so a 12,288-token context is a bit over 1 GB. Weights plus that cache, plus framework overhead, fit in 12 GB with a little room left. The second GPU stays free for `nomic-embed-text` and for spill if you later load a larger chat model.

Ollama keeps both models resident (`OLLAMA_MAX_LOADED_MODELS=2`). `OLLAMA_NUM_PARALLEL=1` matches GraphRAG `concurrent_requests: 1`. The 14B model is not layer-split across the two cards: splitting a model that already fits only adds latency. A model that does **not** fit on one card, such as the 32B option below, is split by Ollama automatically.

`nomic-embed-text` was chosen because it is small, has an 8,192-token window, and returns 768-dimensional vectors. `graphrag init` sets `vector_store.vector_size: 768`. The index probe still overwrites that value from the live embedding response, but the file matches the default so a fresh index is not created at the wrong width.

GraphRAG counts tokens with the `o200k_base` encoding. That is an approximation for Qwen, close enough for chunking, not the model's own tokenizer. Context budgets in the generated config are 8,000 tokens so a prompt plus the completion stays inside the 12,288-token Ollama window.

JSON extraction goes through Ollama's OpenAI-compatible `/v1` endpoint. LiteLLM is configured with `drop_params`, and GraphRAG already repairs slightly broken JSON. Qwen2.5 Instruct is reliable enough for those prompts. If a workflow still returns malformed JSON, lower `max_gleanings` (already 1) or switch to the 32B model below rather than raising concurrency.

### Swapping models

Edit `.env` in the project (or the root `.env` before `docker compose up`) and reindex after an embedding change:

```bash
# Smaller, more context headroom, faster indexing.
GRAPHRAG_COMPLETION_MODEL=qwen2.5:7b-instruct-q5_K_M

# Stronger chat model. About 20 GB, Q4_K_M. Ollama layer-splits it across both
# 12 GB GPUs. Lower OLLAMA_CONTEXT_LENGTH to 8192 if you hit out-of-memory,
# and expect the embedding model to compete for the leftover VRAM.
GRAPHRAG_COMPLETION_MODEL=qwen2.5:32b-instruct-q4_K_M

# Stronger embeddings. 1024 dimensions. Set vector_store.vector_size: 1024
# and delete the old LanceDB directory before indexing again.
GRAPHRAG_EMBEDDING_MODEL=mxbai-embed-large
```

You can also pass the ids once, at init time:

```bash
graphrag init --root ./ragtest --model qwen2.5:7b-instruct-q5_K_M --embedding nomic-embed-text --force
```

`--model` and `--embedding` are written to `.env`. `settings.yaml` reads them back as `${GRAPHRAG_COMPLETION_MODEL}` and `${GRAPHRAG_EMBEDDING_MODEL}`, so later edits to `.env` apply without another init.

Other local knobs in the generated `settings.yaml`:

- `concurrent_requests: 1` for completions and embeddings
- `call_args.timeout: 600` because a local 14B decode is slower than a hosted API
- `drift_search.concurrency: 1`, `n_depth: 2`, `drift_k_followups: 8`
- search context budgets of 8,000 tokens

The API key in `.env` is the placeholder `ollama`. Ollama does not check it. You do not need a real `OPENAI_API_KEY`.

## Guardrail

`GRAPHRAG_LOCAL_ONLY` defaults to enabled. While it is enabled, building a LiteLLM model config or issuing a completion/embedding call checks `api_base` first:

- A missing `api_base` is refused. LiteLLM would otherwise call `https://api.openai.com`.
- Hosts such as `api.openai.com`, `*.openai.azure.com`, `*.cognitiveservices.azure.com`, `api.anthropic.com`, and the other commercial suffixes in `graphrag_llm.config.local_only` are refused. Adding them to `GRAPHRAG_LOCAL_HOSTS` does not override that.
- Localhost, loopback, private IPs, `*.local`, single-label Docker names such as `ollama`, and `host.docker.internal` are allowed.
- Any other public hostname is refused unless it is listed in `GRAPHRAG_LOCAL_HOSTS` (comma-separated). Use that for a self-hosted server on your own DNS name.

Set `GRAPHRAG_LOCAL_ONLY=false` only when you intend to pay an external provider. Do that in the environment before `graphrag index`. The placeholder key and the local `api_base` stay in place until you edit them.

`type: mock` configs are not checked. They never open a socket.

## Faster ingestion

Three settings cut the number of LLM calls during indexing.

`extract_graph.max_gleanings` defaults to `0`. A gleaning of 1 sends a second completion for every chunk. Set it back to `1` in `settings.yaml` when you want that extra pass.

`graphrag init --fast-ingest` writes 80-token chunks with 10 tokens of overlap. Pair it with `graphrag index --method fast`, which builds the graph from noun phrases instead of an extraction prompt. The same preset is `init_workspace(fast_ingest=true)` and `start_index(method="fast")` on the MCP server. `start_index` with `method="fast"` rewrites the chunk size to that preset before the job starts.

`start_index` omits `update` on purpose. If the workspace already has an index, the job is an incremental update. Pass `update=false` for a full rebuild.

## Split extraction and query models

`settings.yaml` defines two completion models:

| Config key | Env var | Default | Used by |
| --- | --- | --- | --- |
| `default_completion_model` | `GRAPHRAG_COMPLETION_MODEL` | `qwen2.5:14b-instruct-q4_K_M` | Community reports and local, global, drift, and basic search |
| `extract_completion_model` | `GRAPHRAG_EXTRACT_MODEL` | `qwen2.5:7b-instruct-q5_K_M` | `extract_graph` and `summarize_descriptions` |

Each model has its own base URL: `GRAPHRAG_API_BASE` and `GRAPHRAG_EXTRACT_API_BASE`. On the Ollama profile both URLs are the Ollama server, so the 7B and 14B models share one runtime and 24 GB is enough to keep them loaded with the embedding model. Point `GRAPHRAG_EXTRACT_API_BASE` at `http://vllm-lb:8000/v1` and `GRAPHRAG_EXTRACT_MODEL` at `Qwen/Qwen2.5-7B-Instruct-AWQ` when the vLLM profile is serving extraction. Leave the query model on the 14B or 32B id when that model is actually loaded. The vLLM profile itself serves the 7B on both GPUs, so query traffic there uses the same 7B unless you switch back to Ollama.

## Docker

Requirements:

- Docker Compose v2
- NVIDIA driver that exposes both GPUs
- On Windows: Docker Desktop, WSL2 backend, and GPU support turned on. Install the NVIDIA driver on Windows. You do not install a second driver inside the WSL distro.

From the repository root, the Ollama profile is the simple default:

```bash
docker compose --profile ollama up --build
```

The first start pulls the 14B query model, the 7B extract model, and `nomic-embed-text` into the `ollama-models` volume, then starts the MCP server. Later starts reuse the volume.

The `vllm` profile is the high-throughput alternative. It does not start the GPU Ollama service. Two vLLM workers each pin one 12 GB GPU and serve `Qwen/Qwen2.5-7B-Instruct-AWQ` with prefix caching, `gpu-memory-utilization` 0.85, and an 8,192-token context. nginx on the Docker name `vllm-lb` spreads requests across them. Embeddings stay on a CPU-only Ollama container (`ollama-embed`) so both GPUs stay on the LLM. Set `concurrent_requests: 12` in the workspace `settings.yaml` (the Ollama default of 1 is too low for two workers).

```bash
docker compose --profile vllm up --build
```

`GRAPHRAG_LOCAL_ONLY` allows the single-label name `vllm-lb`. Inside that profile the MCP server uses `http://vllm-lb:8000/v1` for chat and `http://ollama-embed:11434/v1` for embeddings. The load balancer is also published on host port 8001.

| Service | Address | Role |
| --- | --- | --- |
| `ollama` | `http://127.0.0.1:11434` | Ollama profile. Both GPUs |
| `model-init` | (exits 0) | Pulls the 14B, 7B, and embedding models |
| `graphrag-mcp` | `http://127.0.0.1:8000/mcp` | MCP server for the Ollama profile |
| `vllm-gpu0` / `vllm-gpu1` | internal `:8000` | vLLM profile. One AWQ 7B worker per GPU |
| `vllm-lb` | `http://127.0.0.1:8001` | nginx in front of the two workers |
| `ollama-embed` | `http://ollama-embed:11434` | vLLM profile. CPU embeddings |
| `graphrag-mcp-vllm` | `http://127.0.0.1:8000/mcp` | MCP server for the vLLM profile |

Workspaces are bind-mounted at `./workspaces`. Files you want to copy in with the `add_file` tool go in `./import` (`GRAPHRAG_IMPORT_DIR`).

Inside the GraphRAG container, `GRAPHRAG_API_BASE` is `http://ollama:11434/v1` and both `GRAPHRAG_API_KEY` and `OPENAI_API_KEY` are the placeholder `ollama`. The compose file does not forward a host `OPENAI_API_KEY`.

Check the processes:

```bash
docker compose --profile ollama ps
curl http://127.0.0.1:8000/health
docker compose --profile ollama exec ollama ollama ps
```

To load a different model, change `GRAPHRAG_COMPLETION_MODEL` or `GRAPHRAG_EXTRACT_MODEL` in `.env`, then `docker compose --profile ollama up` again so `model-init` pulls it. Existing workspaces keep the model ids written into their own `.env` until you change that file or re-init with `--force`.

GPU reservation uses the Compose `deploy.resources.reservations.devices` block with `count: all`, which selects every NVIDIA GPU Docker can see. That is the same on Linux and on Docker Desktop.

## Without Docker

Install [Ollama](https://ollama.com/download), pull the same two models, and keep Ollama listening on `127.0.0.1:11434`.

```bash
ollama pull qwen2.5:14b-instruct-q4_K_M
ollama pull qwen2.5:7b-instruct-q5_K_M
ollama pull nomic-embed-text
uv sync --all-packages
uv run graphrag init --root ./ragtest
```

Unset a real `OPENAI_API_KEY` in the shell you use for indexing. The guardrail blocks `api.openai.com` even if that variable is set, as long as `api_base` is the local server and `GRAPHRAG_LOCAL_ONLY` is not `false`. Unsetting the key removes a second way for another tool in the same shell to spend money.

Put `.txt` files in `./ragtest/input`, then:

```bash
uv run graphrag index --root ./ragtest
uv run graphrag query --root ./ragtest --method local "What are the main themes?"
```

Indexing a book on a 14B local model is slow. `concurrent_requests` is 1 on purpose. Start with a few short documents.

## MCP

The server is `graphrag-mcp`.

```bash
# Coding agent launches the process.
uv run graphrag-mcp --transport stdio

# Docker and other HTTP clients. Also serves GET /health and legacy SSE at /sse.
uv run graphrag-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

Tools:

| Tool | What it does |
| --- | --- |
| `list_workspaces` | Workspaces under `GRAPHRAG_WORKSPACES_DIR` (default `./workspaces`) |
| `init_workspace` | `graphrag init` with the local defaults. `fast_ingest=true` writes 80-token chunks |
| `add_document` | Write a `.txt` file into `input/` |
| `add_file` | Copy a `.txt` file from the workspaces directory or `GRAPHRAG_IMPORT_DIR` |
| `list_documents` | Files currently in `input/` |
| `start_index` | `standard` or `fast` (fast also sets 80-token chunks). Omitting `update` incrementally updates an existing index. `update=false` rebuilds. Returns a job id |
| `start_query` | `local`, `global`, `drift`, or `basic` search in the background |
| `query` | Same search, but waits for the answer |
| `get_job` / `list_jobs` | Status, progress, error, and result |
| `index_status` | Documents, parquet tables, and whether an index is present |

`start_index` and `start_query` return immediately. Poll `get_job` until `status` is `succeeded` or `failed`. The answer is `result.response`. Jobs live in the server process. The parquet files in `output/` are what survive a restart.

Only one index job may run per workspace. A second `start_index` fails with the id of the active job.

### Cursor

Streamable HTTP, after `docker compose up`:

```json
{
  "mcpServers": {
    "graphrag": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Stdio, from a checkout, with Ollama already running on the host:

```json
{
  "mcpServers": {
    "graphrag": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/graphrag", "graphrag-mcp", "--transport", "stdio"],
      "env": {
        "GRAPHRAG_LOCAL_ONLY": "true",
        "GRAPHRAG_API_KEY": "ollama",
        "GRAPHRAG_API_BASE": "http://127.0.0.1:11434/v1"
      }
    }
  }
}
```

Clients that only speak the older SSE transport should use `http://127.0.0.1:8000/sse` and start the server with `--transport sse`. One process serves one transport.
