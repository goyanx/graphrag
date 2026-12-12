# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""`graphrag init` writes local model defaults and refuses commercial bases."""

import os
from pathlib import Path
from string import Template

import pytest
import yaml
from graphrag.cli.initialize import initialize_project_at
from graphrag.config.defaults import (
    DEFAULT_API_BASE,
    DEFAULT_COMPLETION_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_EXTRACT_MODEL_ID,
    DEFAULT_LOCAL_API_KEY,
    DEFAULT_VECTOR_SIZE,
    FAST_INGEST_CHUNK_OVERLAP,
    FAST_INGEST_CHUNK_SIZE,
)
from graphrag.config.init_content import INIT_DOTENV, INIT_YAML
from graphrag.config.load_config import load_config
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag_llm.config.local_only import LocalOnlyViolationError

_BANNED = (
    "api.openai.com",
    "gpt-4",
    "gpt-4o",
    "text-embedding-3",
    "text-embedding-ada",
)


def test_init_template_has_no_frontier_defaults() -> None:
    combined = INIT_YAML + "\n" + INIT_DOTENV
    for banned in _BANNED:
        assert banned not in combined
    assert "GRAPHRAG_API_KEY=ollama" in INIT_DOTENV
    assert DEFAULT_COMPLETION_MODEL in INIT_DOTENV
    assert DEFAULT_EMBEDDING_MODEL in INIT_DOTENV
    assert DEFAULT_API_BASE in INIT_DOTENV
    assert "GRAPHRAG_LOCAL_ONLY=true" in INIT_DOTENV


def test_init_template_loads_under_the_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.setenv("GRAPHRAG_API_KEY", DEFAULT_LOCAL_API_KEY)
    monkeypatch.setenv("GRAPHRAG_API_BASE", DEFAULT_API_BASE)
    monkeypatch.setenv("GRAPHRAG_COMPLETION_MODEL", DEFAULT_COMPLETION_MODEL)
    monkeypatch.setenv("GRAPHRAG_EXTRACT_MODEL", DEFAULT_EXTRACT_MODEL)
    monkeypatch.setenv("GRAPHRAG_EXTRACT_API_BASE", DEFAULT_API_BASE)
    monkeypatch.setenv("GRAPHRAG_EMBEDDING_API_BASE", DEFAULT_API_BASE)
    monkeypatch.setenv("GRAPHRAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    data = yaml.load(Template(INIT_YAML).substitute(os.environ), Loader=yaml.FullLoader)
    config = GraphRagConfig.model_validate(data)
    completion = config.get_completion_model_config("default_completion_model")
    embedding = config.get_embedding_model_config("default_embedding_model")
    assert completion.model == DEFAULT_COMPLETION_MODEL
    assert completion.api_base == DEFAULT_API_BASE
    assert completion.api_key == DEFAULT_LOCAL_API_KEY
    assert embedding.model == DEFAULT_EMBEDDING_MODEL
    assert config.concurrent_requests == 1
    assert config.vector_store.vector_size == DEFAULT_VECTOR_SIZE
    assert config.drift_search.concurrency == 1
    assert config.extract_graph.max_gleanings == 0
    assert config.extract_graph.completion_model_id == DEFAULT_EXTRACT_MODEL_ID
    assert config.summarize_descriptions.completion_model_id == DEFAULT_EXTRACT_MODEL_ID
    assert config.community_reports.completion_model_id == "default_completion_model"
    assert config.local_search.completion_model_id == "default_completion_model"
    extract = config.get_completion_model_config(DEFAULT_EXTRACT_MODEL_ID)
    query = config.get_completion_model_config("default_completion_model")
    assert extract.model == DEFAULT_EXTRACT_MODEL
    assert query.model == DEFAULT_COMPLETION_MODEL
    assert extract.api_base == DEFAULT_API_BASE


def test_initialize_project_writes_local_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.delenv("GRAPHRAG_API_BASE", raising=False)
    root = tmp_path / "workspace"
    initialize_project_at(
        root,
        force=False,
        model="qwen2.5:7b-instruct-q5_K_M",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )
    dotenv = (root / ".env").read_text(encoding="utf-8")
    settings = (root / "settings.yaml").read_text(encoding="utf-8")
    assert "GRAPHRAG_COMPLETION_MODEL=qwen2.5:7b-instruct-q5_K_M" in dotenv
    assert "GRAPHRAG_API_KEY=ollama" in dotenv
    assert "api.openai.com" not in settings
    assert "gpt-4" not in settings
    assert (root / "input").is_dir()
    assert (root / "prompts" / "extract_graph.txt").is_file()

    previous = Path.cwd()
    try:
        config = load_config(root)
    finally:
        os.chdir(previous)
    assert config.get_completion_model_config("default_completion_model").model == (
        "qwen2.5:7b-instruct-q5_K_M"
    )
    assert (
        config.get_completion_model_config("default_completion_model").api_base
        == DEFAULT_API_BASE
    )


def test_initialize_project_refuses_a_commercial_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.setenv("GRAPHRAG_API_BASE", "https://api.openai.com/v1")
    root = tmp_path / "blocked"
    with pytest.raises(LocalOnlyViolationError, match="commercial model API"):
        initialize_project_at(
            root,
            force=False,
            model=DEFAULT_COMPLETION_MODEL,
            embedding_model=DEFAULT_EMBEDDING_MODEL,
        )
    assert not (root / "settings.yaml").exists()


def test_fast_ingest_preset_writes_short_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.delenv("GRAPHRAG_API_BASE", raising=False)
    root = tmp_path / "fast"
    initialize_project_at(
        root,
        force=False,
        model=DEFAULT_COMPLETION_MODEL,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        fast_ingest=True,
    )
    previous = Path.cwd()
    try:
        config = load_config(root)
    finally:
        os.chdir(previous)
    assert config.chunking.size == FAST_INGEST_CHUNK_SIZE
    assert config.chunking.overlap == FAST_INGEST_CHUNK_OVERLAP
    assert FAST_INGEST_CHUNK_SIZE == 80
    assert 50 <= FAST_INGEST_CHUNK_SIZE <= 100
