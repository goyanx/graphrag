# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""CLI implementation of the initialization subcommand."""

import logging
import os
from pathlib import Path

from graphrag_llm.config.local_only import enforce_local_only, local_only_enabled

from graphrag.config.defaults import (
    DEFAULT_API_BASE,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_MODEL_PROVIDER,
    graphrag_config_defaults,
)
from graphrag.config.fast_ingest import apply_fast_ingest_text
from graphrag.config.init_content import INIT_YAML, build_dotenv
from graphrag.prompts.index.community_report import (
    COMMUNITY_REPORT_PROMPT,
)
from graphrag.prompts.index.community_report_text_units import (
    COMMUNITY_REPORT_TEXT_PROMPT,
)
from graphrag.prompts.index.extract_claims import EXTRACT_CLAIMS_PROMPT
from graphrag.prompts.index.extract_graph import GRAPH_EXTRACTION_PROMPT
from graphrag.prompts.index.summarize_descriptions import SUMMARIZE_PROMPT
from graphrag.prompts.query.basic_search_system_prompt import BASIC_SEARCH_SYSTEM_PROMPT
from graphrag.prompts.query.drift_search_system_prompt import (
    DRIFT_LOCAL_SYSTEM_PROMPT,
    DRIFT_REDUCE_PROMPT,
)
from graphrag.prompts.query.global_search_knowledge_system_prompt import (
    GENERAL_KNOWLEDGE_INSTRUCTION,
)
from graphrag.prompts.query.global_search_map_system_prompt import MAP_SYSTEM_PROMPT
from graphrag.prompts.query.global_search_reduce_system_prompt import (
    REDUCE_SYSTEM_PROMPT,
)
from graphrag.prompts.query.local_search_system_prompt import LOCAL_SEARCH_SYSTEM_PROMPT
from graphrag.prompts.query.question_gen_system_prompt import QUESTION_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def initialize_project_at(
    path: Path,
    force: bool,
    model: str,
    embedding_model: str,
    *,
    fast_ingest: bool = False,
    extract_model: str | None = None,
) -> None:
    """
    Initialize the project at the given path.

    Parameters
    ----------
    path : Path
        The path at which to initialize the project.
    force : bool
        Whether to force initialization even if the project already exists.
    model : str
        Query and community-report model id.
    embedding_model : str
        Embedding model id.
    fast_ingest : bool
        Write the short-chunk preset used with ``--method fast``.
    extract_model : str | None
        Extraction model id. Defaults to the 7B quant.

    Raises
    ------
    ValueError
        If the project already exists and force is False.
    """
    logger.info("Initializing project at %s", path)
    root = Path(path).resolve()
    settings_yaml = root / "settings.yaml"
    if settings_yaml.exists() and not force:
        msg = f"Project already initialized at {root}"
        raise ValueError(msg)

    api_base = os.environ.get("GRAPHRAG_API_BASE", DEFAULT_API_BASE)
    extract_api_base = os.environ.get("GRAPHRAG_EXTRACT_API_BASE", api_base)
    embedding_api_base = os.environ.get("GRAPHRAG_EMBEDDING_API_BASE", api_base)
    if local_only_enabled():
        # Fail before writing files or opening a socket. A missing or commercial
        # base would otherwise be saved and used on the next index.
        enforce_local_only(
            model=model,
            model_provider=DEFAULT_MODEL_PROVIDER,
            api_bases=[api_base, extract_api_base, embedding_api_base],
        )

    root.mkdir(parents=True, exist_ok=True)
    input_path = (
        root / (graphrag_config_defaults.input_storage.base_dir or "input")
    ).resolve()
    input_path.mkdir(parents=True, exist_ok=True)
    settings_text = INIT_YAML
    if fast_ingest:
        settings_text = apply_fast_ingest_text(settings_text)
    settings_yaml.write_text(settings_text, encoding="utf-8", errors="strict")

    dotenv = root / ".env"
    if not dotenv.exists() or force:
        dotenv.write_text(
            build_dotenv(
                completion_model=model,
                embedding_model=embedding_model,
                extract_model=extract_model or DEFAULT_EXTRACT_MODEL,
                api_base=api_base,
                extract_api_base=extract_api_base,
                embedding_api_base=embedding_api_base,
            ),
            encoding="utf-8",
            errors="strict",
        )

    prompts_dir = root / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    prompts = {
        "extract_graph": GRAPH_EXTRACTION_PROMPT,
        "summarize_descriptions": SUMMARIZE_PROMPT,
        "extract_claims": EXTRACT_CLAIMS_PROMPT,
        "community_report_graph": COMMUNITY_REPORT_PROMPT,
        "community_report_text": COMMUNITY_REPORT_TEXT_PROMPT,
        "drift_search_system_prompt": DRIFT_LOCAL_SYSTEM_PROMPT,
        "drift_reduce_prompt": DRIFT_REDUCE_PROMPT,
        "global_search_map_system_prompt": MAP_SYSTEM_PROMPT,
        "global_search_reduce_system_prompt": REDUCE_SYSTEM_PROMPT,
        "global_search_knowledge_system_prompt": GENERAL_KNOWLEDGE_INSTRUCTION,
        "local_search_system_prompt": LOCAL_SEARCH_SYSTEM_PROMPT,
        "basic_search_system_prompt": BASIC_SEARCH_SYSTEM_PROMPT,
        "question_gen_system_prompt": QUESTION_SYSTEM_PROMPT,
    }

    for name, content in prompts.items():
        prompt_file = prompts_dir / f"{name}.txt"
        if not prompt_file.exists() or force:
            prompt_file.write_text(content, encoding="utf-8", errors="strict")
