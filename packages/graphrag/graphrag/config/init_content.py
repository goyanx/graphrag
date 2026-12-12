# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Content for the init CLI command to generate a default configuration."""

import graphrag.config.defaults as defs
from graphrag.config.defaults import (
    graphrag_config_defaults,
    vector_store_defaults,
)


def build_dotenv(
    *,
    completion_model: str | None = None,
    embedding_model: str | None = None,
    extract_model: str | None = None,
    api_base: str | None = None,
    extract_api_base: str | None = None,
    embedding_api_base: str | None = None,
    api_key: str | None = None,
) -> str:
    """Build a .env that points GraphRAG at a local OpenAI-compatible server.

    Parameters
    ----------
    completion_model : str | None
        Query and community-report model id. Defaults to the local Qwen2.5 14B quant.
    embedding_model : str | None
        Embedding model id. Defaults to nomic-embed-text.
    extract_model : str | None
        Model id for graph extraction and description summaries. Defaults to a 7B quant.
    api_base : str | None
        OpenAI-compatible base URL for the query model.
    extract_api_base : str | None
        Base URL for the extract model. Defaults to ``api_base``.
    embedding_api_base : str | None
        Base URL for embeddings. Defaults to ``api_base``.
    api_key : str | None
        Placeholder key. Ollama does not check it. Never write a real provider key here.

    Returns
    -------
    str
        The .env file contents.

    Raises
    ------
    ValueError
        If any value contains a newline.
    """
    shared_base = api_base or defs.DEFAULT_API_BASE
    values = {
        "completion model": completion_model or defs.DEFAULT_COMPLETION_MODEL,
        "embedding model": embedding_model or defs.DEFAULT_EMBEDDING_MODEL,
        "extract model": extract_model or defs.DEFAULT_EXTRACT_MODEL,
        "api_base": shared_base,
        "extract api_base": extract_api_base or shared_base,
        "embedding api_base": embedding_api_base or shared_base,
        "api_key": api_key or defs.DEFAULT_LOCAL_API_KEY,
    }
    for label, value in values.items():
        if "\n" in value or "\r" in value or "\x00" in value:
            msg = f"{label} must be a single line."
            raise ValueError(msg)
    completion, embedding, extract, base, extract_base, embedding_base, key = (
        values.values()
    )
    return (
        "# Placeholder for the local server. This is not an OpenAI secret.\n"
        f"GRAPHRAG_API_KEY={key}\n"
        f"GRAPHRAG_API_BASE={base}\n"
        f"GRAPHRAG_EXTRACT_API_BASE={extract_base}\n"
        f"GRAPHRAG_EMBEDDING_API_BASE={embedding_base}\n"
        "# Refuse commercial model APIs unless this is set to false on purpose.\n"
        "GRAPHRAG_LOCAL_ONLY=true\n"
        "# Query and community reports. About 9 GB.\n"
        f"GRAPHRAG_COMPLETION_MODEL={completion}\n"
        "# Graph extraction and description summaries. About 5.5 GB.\n"
        f"GRAPHRAG_EXTRACT_MODEL={extract}\n"
        f"GRAPHRAG_EMBEDDING_MODEL={embedding}\n"
    )


INIT_YAML = f"""\
### This config file contains required core defaults that must be set, along with a handful of common optional settings.
### For a full list of available settings, see https://microsoft.github.io/graphrag/config/yaml/

### LLM settings ###
## Local OpenAI-compatible server (Ollama by default). model_provider "openai" is the
## wire protocol, not a hosted frontier API. Names and the base URL come from .env.
## GRAPHRAG_LOCAL_ONLY defaults to true and rejects commercial API hosts.
## One request at a time, with a long timeout, matches a single local GPU.
## The vLLM profile can raise concurrent_requests to 12.

concurrent_requests: {graphrag_config_defaults.concurrent_requests}

completion_models:
  {defs.DEFAULT_COMPLETION_MODEL_ID}:
    model_provider: {defs.DEFAULT_MODEL_PROVIDER}
    model: ${{GRAPHRAG_COMPLETION_MODEL}}
    auth_method: {defs.DEFAULT_COMPLETION_MODEL_AUTH_TYPE}
    api_base: ${{GRAPHRAG_API_BASE}}
    api_key: ${{GRAPHRAG_API_KEY}}
    call_args:
      timeout: {defs.DEFAULT_REQUEST_TIMEOUT_SECONDS}
    retry:
      type: exponential_backoff
      max_retries: 3

  {defs.DEFAULT_EXTRACT_MODEL_ID}:
    model_provider: {defs.DEFAULT_MODEL_PROVIDER}
    model: ${{GRAPHRAG_EXTRACT_MODEL}}
    auth_method: {defs.DEFAULT_COMPLETION_MODEL_AUTH_TYPE}
    api_base: ${{GRAPHRAG_EXTRACT_API_BASE}}
    api_key: ${{GRAPHRAG_API_KEY}}
    call_args:
      timeout: {defs.DEFAULT_REQUEST_TIMEOUT_SECONDS}
    retry:
      type: exponential_backoff
      max_retries: 3

embedding_models:
  {defs.DEFAULT_EMBEDDING_MODEL_ID}:
    model_provider: {defs.DEFAULT_MODEL_PROVIDER}
    model: ${{GRAPHRAG_EMBEDDING_MODEL}}
    auth_method: {defs.DEFAULT_EMBEDDING_MODEL_AUTH_TYPE}
    api_base: ${{GRAPHRAG_EMBEDDING_API_BASE}}
    api_key: ${{GRAPHRAG_API_KEY}}
    call_args:
      timeout: {defs.DEFAULT_REQUEST_TIMEOUT_SECONDS}
    retry:
      type: exponential_backoff
      max_retries: 3

### Document processing settings ###

input:
  type: {graphrag_config_defaults.input.type.value} # [csv, text, json, jsonl]

chunking:
  type: {graphrag_config_defaults.chunking.type}
  size: {graphrag_config_defaults.chunking.size}
  overlap: {graphrag_config_defaults.chunking.overlap}
  encoding_model: {graphrag_config_defaults.chunking.encoding_model}

### Storage settings ###
## If blob storage is specified in the following four sections,
## connection_string and container_name must be provided

input_storage:
  type: {graphrag_config_defaults.input_storage.type} # [file, blob, cosmosdb]
  base_dir: "{graphrag_config_defaults.input_storage.base_dir}"

output_storage:
  type: {graphrag_config_defaults.output_storage.type} # [file, blob, cosmosdb]
  base_dir: "{graphrag_config_defaults.output_storage.base_dir}"

reporting:
  type: {graphrag_config_defaults.reporting.type.value} # [file, blob]
  base_dir: "{graphrag_config_defaults.reporting.base_dir}"

cache:
  type: {graphrag_config_defaults.cache.type} # [json, memory, sqlite, none]
  storage:
    type: {graphrag_config_defaults.cache.storage.type} # [file, blob, cosmosdb]
    base_dir: "{graphrag_config_defaults.cache.storage.base_dir}"
  # database_name: "{graphrag_config_defaults.cache.database_name}" # Only used when type is sqlite
    
vector_store:
  type: {vector_store_defaults.type}
  db_uri: {vector_store_defaults.db_uri}
  ## 768 matches nomic-embed-text. Change this and reindex if you swap embedding models.
  vector_size: {defs.DEFAULT_VECTOR_SIZE}

### Workflow settings ###

embed_text:
  embedding_model_id: {graphrag_config_defaults.embed_text.embedding_model_id}

extract_graph:
  completion_model_id: {graphrag_config_defaults.extract_graph.completion_model_id}
  prompt: "prompts/extract_graph.txt"
  entity_types: [{",".join(graphrag_config_defaults.extract_graph.entity_types)}]
  max_gleanings: {graphrag_config_defaults.extract_graph.max_gleanings}

summarize_descriptions:
  completion_model_id: {graphrag_config_defaults.summarize_descriptions.completion_model_id}
  prompt: "prompts/summarize_descriptions.txt"
  max_length: {graphrag_config_defaults.summarize_descriptions.max_length}

extract_graph_nlp:
  text_analyzer:
    extractor_type: {graphrag_config_defaults.extract_graph_nlp.text_analyzer.extractor_type.value} # [regex_english, syntactic_parser, cfg]

cluster_graph:
  max_cluster_size: {graphrag_config_defaults.cluster_graph.max_cluster_size}

extract_claims:
  enabled: false
  completion_model_id: {graphrag_config_defaults.extract_claims.completion_model_id}
  prompt: "prompts/extract_claims.txt"
  description: "{graphrag_config_defaults.extract_claims.description}"
  max_gleanings: {graphrag_config_defaults.extract_claims.max_gleanings}

community_reports:
  completion_model_id: {graphrag_config_defaults.community_reports.completion_model_id}
  graph_prompt: "prompts/community_report_graph.txt"
  text_prompt: "prompts/community_report_text.txt"
  max_length: {graphrag_config_defaults.community_reports.max_length}
  max_input_length: {graphrag_config_defaults.community_reports.max_input_length}

snapshots:
  graphml: false
  embeddings: false

### Query settings ###
## The prompt locations are required here, but each search method has a number of optional knobs that can be tuned.
## See the config docs: https://microsoft.github.io/graphrag/config/yaml/#query

local_search:
  completion_model_id: {graphrag_config_defaults.local_search.completion_model_id}
  embedding_model_id: {graphrag_config_defaults.local_search.embedding_model_id}
  prompt: "prompts/local_search_system_prompt.txt"
  max_context_tokens: {graphrag_config_defaults.local_search.max_context_tokens}

global_search:
  completion_model_id: {graphrag_config_defaults.global_search.completion_model_id}
  map_prompt: "prompts/global_search_map_system_prompt.txt"
  reduce_prompt: "prompts/global_search_reduce_system_prompt.txt"
  knowledge_prompt: "prompts/global_search_knowledge_system_prompt.txt"
  max_context_tokens: {graphrag_config_defaults.global_search.max_context_tokens}
  data_max_tokens: {graphrag_config_defaults.global_search.data_max_tokens}

drift_search:
  completion_model_id: {graphrag_config_defaults.drift_search.completion_model_id}
  embedding_model_id: {graphrag_config_defaults.drift_search.embedding_model_id}
  prompt: "prompts/drift_search_system_prompt.txt"
  reduce_prompt: "prompts/drift_search_reduce_prompt.txt"
  concurrency: {graphrag_config_defaults.drift_search.concurrency}
  n_depth: {graphrag_config_defaults.drift_search.n_depth}
  drift_k_followups: {graphrag_config_defaults.drift_search.drift_k_followups}
  data_max_tokens: {graphrag_config_defaults.drift_search.data_max_tokens}

basic_search:
  completion_model_id: {graphrag_config_defaults.basic_search.completion_model_id}
  embedding_model_id: {graphrag_config_defaults.basic_search.embedding_model_id}
  prompt: "prompts/basic_search_system_prompt.txt"
  max_context_tokens: {graphrag_config_defaults.basic_search.max_context_tokens}
"""

INIT_DOTENV = build_dotenv()
