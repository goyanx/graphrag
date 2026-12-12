# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Local-only guardrail: commercial endpoints fail before any model HTTP call."""

from unittest.mock import Mock

import litellm
import pytest
from graphrag_llm.completion.lite_llm_completion import _create_base_completions
from graphrag_llm.config import AuthMethod, ModelConfig
from graphrag_llm.config.local_only import LocalOnlyViolationError, local_only_enabled
from graphrag_llm.embedding.lite_llm_embedding import _create_base_embeddings
from graphrag_llm.types import LLMCompletionResponse
from pydantic import ValidationError

LOCAL_BASE = "http://127.0.0.1:11434/v1"
LOCAL_MODEL = "qwen2.5:14b-instruct-q4_K_M"


def _litellm_config(**overrides: object) -> ModelConfig:
    payload: dict[str, object] = {
        "type": "litellm",
        "model_provider": "openai",
        "model": LOCAL_MODEL,
        "api_key": "ollama",
        "api_base": LOCAL_BASE,
        "auth_method": AuthMethod.ApiKey,
        "call_args": {},
    }
    payload.update(overrides)
    return ModelConfig.model_validate(payload)


def test_local_only_defaults_to_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRAPHRAG_LOCAL_ONLY", raising=False)
    assert local_only_enabled() is True


@pytest.mark.parametrize("value", ["false", "False", "0", "no", "off", "disabled"])
def test_local_only_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", value)
    assert local_only_enabled() is False


def test_local_endpoint_and_placeholder_key_are_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    config = _litellm_config()
    assert config.api_base == LOCAL_BASE
    assert config.api_key == "ollama"
    assert config.model == LOCAL_MODEL


@pytest.mark.parametrize(
    "api_base",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
        "http://10.1.2.3:8000/v1",
        "http://192.168.1.20:11434/v1",
        "http://172.16.0.4:11434/v1",
        "http://ollama:11434/v1",
        "http://vllm-lb:8000/v1",
        "http://host.docker.internal:11434/v1",
        "https://llm.local:11434/v1",
    ],
)
def test_private_and_docker_hosts_are_allowed(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    config = _litellm_config(api_base=api_base)
    assert config.api_base == api_base


def test_missing_api_base_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    with pytest.raises(ValidationError, match="api_base is missing"):
        _litellm_config(api_base=None)


def test_missing_api_base_is_allowed_when_opted_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "false")
    config = _litellm_config(api_base=None, model="gpt-4.1")
    assert config.api_base is None


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com",
        "https://my-resource.openai.azure.com",
        "https://my-resource.cognitiveservices.azure.com",
        "https://api.anthropic.com",
        "https://api.groq.com/openai/v1",
        "https://generativelanguage.googleapis.com",
        "https://openrouter.ai/api/v1",
    ],
)
def test_commercial_endpoints_are_refused(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    with pytest.raises(ValidationError, match="commercial model API"):
        _litellm_config(api_base=api_base, model="gpt-4o")


def test_commercial_endpoint_is_allowed_only_when_opted_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "false")
    config = _litellm_config(
        api_base="https://api.openai.com/v1", model="gpt-4o", api_key="sk-test"
    )
    assert config.api_base == "https://api.openai.com/v1"


def test_allow_list_cannot_reenable_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.setenv("GRAPHRAG_LOCAL_HOSTS", "api.openai.com")
    with pytest.raises(ValidationError, match="commercial model API"):
        _litellm_config(api_base="https://api.openai.com/v1")


def test_allow_list_permits_a_self_hosted_public_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.setenv("GRAPHRAG_LOCAL_HOSTS", "gpu.example.com")
    config = _litellm_config(api_base="http://gpu.example.com:11434/v1")
    assert config.api_base == "http://gpu.example.com:11434/v1"


def test_public_hostname_is_refused_without_allow_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    monkeypatch.delenv("GRAPHRAG_LOCAL_HOSTS", raising=False)
    with pytest.raises(ValidationError, match="not local or private"):
        _litellm_config(api_base="http://gpu.example.com:11434/v1")


def test_call_args_cannot_hide_a_commercial_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    with pytest.raises(ValidationError, match="commercial model API"):
        _litellm_config(call_args={"api_base": "https://api.openai.com/v1"})


def test_mock_provider_is_not_subject_to_the_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    config = ModelConfig.model_validate({
        "type": "mock",
        "model_provider": "openai",
        "model": "gpt-4o",
    })
    assert config.type == "mock"


def test_completion_does_not_call_litellm_for_a_commercial_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    request = Mock(side_effect=AssertionError("litellm.completion must not be called"))
    monkeypatch.setattr(litellm, "completion", request)
    config = _litellm_config()
    completion, _async_completion = _create_base_completions(
        model_config=config,
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    with pytest.raises(LocalOnlyViolationError, match="commercial model API"):
        completion(messages="hello", api_base="https://api.openai.com/v1")
    request.assert_not_called()


def test_completion_reaches_litellm_for_a_local_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    response = litellm.ModelResponse(
        model=LOCAL_MODEL,
        choices=[{"message": {"role": "assistant", "content": "hello"}}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    request = Mock(return_value=response)
    monkeypatch.setattr(litellm, "completion", request)
    config = _litellm_config()
    completion, _async_completion = _create_base_completions(
        model_config=config,
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    result = completion(messages="hello")
    request.assert_called_once()
    assert request.call_args.kwargs["api_base"] == LOCAL_BASE
    assert request.call_args.kwargs["api_key"] == "ollama"
    assert isinstance(result, LLMCompletionResponse)
    assert result.content == "hello"


def test_embedding_does_not_call_litellm_without_a_local_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LOCAL_ONLY", "true")
    request = Mock(side_effect=AssertionError("litellm.embedding must not be called"))
    monkeypatch.setattr(litellm, "embedding", request)
    # Skip validation, then prove the call-site guard still runs first.
    config = ModelConfig.model_construct(
        type="litellm",
        model_provider="openai",
        model="text-embedding-3-large",
        api_key="sk-test",
        api_base=None,
        api_version=None,
        auth_method=AuthMethod.ApiKey,
        call_args={},
        azure_deployment_name=None,
        mock_responses=[],
    )
    embedding, _async_embedding = _create_base_embeddings(
        model_config=config,
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    with pytest.raises(LocalOnlyViolationError, match="api_base is missing"):
        embedding(input=["hello"])
    request.assert_not_called()
