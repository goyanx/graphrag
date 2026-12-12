# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""MCP workspace tools and the background job lifecycle, with models mocked."""

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from graphrag.config.defaults import FAST_INGEST_CHUNK_OVERLAP, FAST_INGEST_CHUNK_SIZE
from graphrag.config.load_config import load_config
from graphrag.mcp.server import build_server
from graphrag.mcp.service import GraphRagService

_TABLES = (
    "documents",
    "text_units",
    "entities",
    "relationships",
    "communities",
    "community_reports",
)


def _service(tmp_path: Path, **runners: Any) -> GraphRagService:
    return GraphRagService(tmp_path / "workspaces", **runners)


def test_workspace_ingest_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.delenv("GRAPHRAG_API_BASE", raising=False)
    service = _service(tmp_path)
    assert service.list_workspaces() == []

    created = service.init_workspace("notes")
    assert created["name"] == "notes"
    assert Path(created["path"], "settings.yaml").is_file()
    dotenv = Path(created["path"], ".env").read_text(encoding="utf-8")
    assert "GRAPHRAG_API_KEY=ollama" in dotenv
    assert "api.openai.com" not in Path(created["path"], "settings.yaml").read_text(
        encoding="utf-8"
    )

    added = service.add_document("notes", "chapter-1", "Scrooge kept a counting house.")
    assert added["name"] == "chapter-1.txt"
    copied_source = tmp_path / "workspaces" / "extra.txt"
    copied_source.write_text("A second source.", encoding="utf-8")
    copied = service.add_file("notes", str(copied_source))
    assert copied["name"] == "extra.txt"
    names = {item["name"] for item in service.list_documents("notes")}
    assert names == {"chapter-1.txt", "extra.txt"}

    status = service.index_status("notes")
    assert status["indexed"] is False
    assert status["config_error"] is None
    assert status["tables"]["entities"] is False
    assert len(status["documents"]) == 2
    assert service.list_workspaces()[0]["documents"] == 2


def test_rejects_path_escape_and_foreign_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    service = _service(tmp_path)
    service.init_workspace("notes")
    with pytest.raises(ValueError, match="invalid"):
        service.init_workspace("../outside")
    with pytest.raises(ValueError, match="file name"):
        service.add_document("notes", "../secret.txt", "nope")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        service.add_file("notes", str(outside))


def test_index_job_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    started = threading.Event()
    release = threading.Event()
    seen: dict[str, Any] = {}

    def index_runner(
        *, workspace: Path, method: str, update: bool, progress: Any
    ) -> dict[str, Any]:
        seen["workspace"] = workspace
        seen["method"] = method
        seen["update"] = update
        progress("extracting graph")
        started.set()
        assert release.wait(5)
        progress("writing parquet")
        return {
            "method": method,
            "update": update,
            "workflows": [{"workflow": "extract_graph", "error": None}],
        }

    service = _service(tmp_path, index_runner=index_runner)
    service.init_workspace("notes")
    service.add_document("notes", "doc", "Some text for the index.")
    queued = service.start_index("notes", method="fast", update=True)
    assert queued["status"] == "queued"
    assert queued["kind"] == "index"
    assert started.wait(5)
    running = service.get_job(queued["id"])
    assert running["status"] == "running"
    assert running["progress"] == "extracting graph"
    with pytest.raises(ValueError, match="already has an index job"):
        service.start_index("notes")
    release.set()
    _wait_for(service, queued["id"], "succeeded")
    finished = service.get_job(queued["id"])
    assert finished["result"]["method"] == "fast"
    assert finished["result"]["update"] is True
    assert seen["method"] == "fast"
    assert service.list_jobs("notes")[0]["id"] == queued["id"]


def test_index_job_failure_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")

    def index_runner(**_kwargs: Any) -> dict[str, Any]:
        msg = "model refused the schema"
        raise RuntimeError(msg)

    service = _service(tmp_path, index_runner=index_runner)
    service.init_workspace("notes")
    queued = service.start_index("notes")
    finished = _wait_for(service, queued["id"], "failed")
    assert finished["error"] is not None
    assert "model refused the schema" in finished["error"]


def test_query_and_query_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    calls: list[str] = []

    def query_runner(
        *,
        workspace: Path,
        query: str,
        method: str,
        community_level: int,
        response_type: str,
        progress: Any,
    ) -> dict[str, Any]:
        calls.append(method)
        progress(f"searching {workspace.name}")
        assert community_level == 2
        assert response_type == "Multiple Paragraphs"
        return {"method": method, "response": f"answer:{query}"}

    service = _service(tmp_path, query_runner=query_runner)
    service.init_workspace("notes")
    direct = service.query("notes", "Who is Scrooge?", method="local")
    assert direct == {"method": "local", "response": "answer:Who is Scrooge?"}

    queued = service.start_query("notes", "Top themes?", method="global")
    finished = _wait_for(service, queued["id"], "succeeded")
    assert finished["kind"] == "query"
    assert finished["result"]["response"] == "answer:Top themes?"
    assert calls == ["local", "global"]
    with pytest.raises(ValueError, match="Unknown query method"):
        service.query("notes", "hi", method="web")


def test_index_status_sees_output_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    service = _service(tmp_path)
    service.init_workspace("notes")
    output = Path(service.root, "notes", "output")
    output.mkdir()
    for name in _TABLES:
        (output / f"{name}.parquet").write_bytes(b"parquet")
    status = service.index_status("notes")
    assert status["indexed"] is True
    assert all(status["tables"].values())


def test_mcp_tools_cover_the_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")

    def index_runner(**_kwargs: Any) -> dict[str, Any]:
        return {"method": "standard", "update": False, "workflows": []}

    def query_runner(**_kwargs: Any) -> dict[str, Any]:
        return {"method": "drift", "response": "drift answer"}

    service = _service(tmp_path, index_runner=index_runner, query_runner=query_runner)
    server = build_server(service)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}  # noqa: SLF001
    expected = {
        "list_workspaces",
        "init_workspace",
        "add_document",
        "add_file",
        "list_documents",
        "start_index",
        "start_query",
        "query",
        "get_job",
        "list_jobs",
        "index_status",
    }
    assert expected <= set(tools)
    assert any(route.path == "/health" for route in server._custom_starlette_routes)  # noqa: SLF001

    created = json.loads(tools["init_workspace"].fn(name="demo"))
    assert created["name"] == "demo"
    added = json.loads(
        tools["add_document"].fn(workspace="demo", name="a", text="hello graph")
    )
    assert added["name"] == "a.txt"
    documents = json.loads(tools["list_documents"].fn(workspace="demo"))
    assert documents[0]["name"] == "a.txt"
    queued = json.loads(
        tools["start_index"].fn(workspace="demo", method="standard", update=False)
    )
    finished = _wait_for(service, queued["id"], "succeeded")
    assert finished["status"] == "succeeded"
    polled = json.loads(tools["get_job"].fn(job_id=queued["id"]))
    assert polled["status"] == "succeeded"
    answer = json.loads(
        tools["query"].fn(workspace="demo", query="themes?", method="drift")
    )
    assert answer["response"] == "drift answer"
    listed = json.loads(tools["list_workspaces"].fn())
    assert listed[0]["name"] == "demo"
    status = json.loads(tools["index_status"].fn(workspace="demo"))
    assert status["documents"][0]["name"] == "a.txt"


def test_start_index_updates_when_an_index_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    seen: dict[str, Any] = {}

    def index_runner(**kwargs: Any) -> dict[str, Any]:
        seen["update"] = kwargs["update"]
        seen["method"] = kwargs["method"]
        return {"method": kwargs["method"], "update": kwargs["update"], "workflows": []}

    service = _service(tmp_path, index_runner=index_runner)
    service.init_workspace("notes")
    first = service.start_index("notes", method="standard")
    _wait_for(service, first["id"], "succeeded")
    assert seen["update"] is False

    output = Path(service.root, "notes", "output")
    output.mkdir(parents=True)
    for name in ("entities", "communities", "community_reports", "text_units"):
        (output / f"{name}.parquet").write_bytes(b"parquet")
    second = service.start_index("notes", method="standard")
    finished = _wait_for(service, second["id"], "succeeded")
    assert finished["result"]["update"] is True
    assert seen["update"] is True

    third = service.start_index("notes", method="standard", update=False)
    _wait_for(service, third["id"], "succeeded")
    assert seen["update"] is False


def test_fast_ingest_preset_from_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    seen: dict[str, Any] = {}

    def index_runner(**kwargs: Any) -> dict[str, Any]:
        seen["method"] = kwargs["method"]
        return {"method": kwargs["method"], "update": kwargs["update"], "workflows": []}

    service = _service(tmp_path, index_runner=index_runner)
    created = service.init_workspace("notes", fast_ingest=True)
    assert created["fast_ingest"] is True
    previous = Path.cwd()
    try:
        config = load_config(created["path"])
    finally:
        os.chdir(previous)
    assert config.chunking.size == FAST_INGEST_CHUNK_SIZE
    assert config.chunking.overlap == FAST_INGEST_CHUNK_OVERLAP

    service.init_workspace("wide")
    queued = service.start_index("wide", method="fast", update=False)
    _wait_for(service, queued["id"], "succeeded")
    assert seen["method"] == "fast"
    previous = Path.cwd()
    try:
        wide = load_config(Path(service.root, "wide"))
    finally:
        os.chdir(previous)
    assert wide.chunking.size == FAST_INGEST_CHUNK_SIZE


def _wait_for(service: GraphRagService, job_id: str, status: str) -> dict[str, Any]:
    """Poll until a job leaves the running state."""
    import time

    for _ in range(50):
        snapshot = service.get_job(job_id)
        if snapshot["status"] in {"succeeded", "failed"}:
            assert snapshot["status"] == status
            return snapshot
        time.sleep(0.02)
    msg = f"job {job_id} did not reach {status}"
    raise AssertionError(msg)
