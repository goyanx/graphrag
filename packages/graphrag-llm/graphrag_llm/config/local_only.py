# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Refuse commercial LLM endpoints unless the operator opts out.

``GRAPHRAG_LOCAL_ONLY`` defaults to enabled. While it is enabled, a model
configuration must name an ``api_base`` on localhost, a private address, a
single-label Docker DNS name, or a host listed in ``GRAPHRAG_LOCAL_HOSTS``.
Known paid frontier hosts (OpenAI, Azure OpenAI, Anthropic, and others) are
rejected even if they are added to the allow list. Set
``GRAPHRAG_LOCAL_ONLY=false`` only when an external API is intentional.
"""

from __future__ import annotations

import ipaddress
import os
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from collections.abc import Mapping

# Hosts that bill for frontier models. Matched on the full hostname or as a
# suffix, so ``api.openai.com`` and ``my-resource.openai.azure.com`` are both
# covered. This list is the LLM ``api_base`` only; storage connection strings
# are a different setting.
COMMERCIAL_HOST_SUFFIXES: tuple[str, ...] = (
    "openai.com",
    "azure.com",
    "amazonaws.com",
    "anthropic.com",
    "groq.com",
    "mistral.ai",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "cohere.ai",
    "cohere.com",
    "deepseek.com",
    "api.x.ai",
    "together.ai",
    "together.xyz",
    "fireworks.ai",
    "perplexity.ai",
    "openrouter.ai",
    "githubcopilot.com",
    "moonshot.ai",
    "moonshot.cn",
    "api.nvidia.com",
)

_ALWAYS_LOCAL_HOSTS = frozenset({
    "localhost",
    "host.docker.internal",
    "host.containers.internal",
    "gateway.docker.internal",
    "kubernetes.docker.internal",
})

_DISABLED_VALUES = frozenset({"0", "false", "no", "off", "disabled"})


class LocalOnlyViolationError(ValueError):
    """A model config would send traffic to a non-local LLM endpoint."""


def local_only_enabled() -> bool:
    """Return whether commercial LLM endpoints must be rejected.

    The default is enabled. Only an explicit false-like value of
    ``GRAPHRAG_LOCAL_ONLY`` turns the guardrail off.

    Returns
    -------
    bool
        True when requests must stay on a local or private endpoint.
    """
    raw = os.environ.get("GRAPHRAG_LOCAL_ONLY", "true").strip().lower()
    return raw not in _DISABLED_VALUES


def guard_litellm_request(
    *,
    model: str,
    model_provider: str,
    api_base: str | None,
    call_args: Mapping[str, object] | None,
    request_args: Mapping[str, object] | None = None,
) -> None:
    """Reject a LiteLLM call whose effective endpoint is not local.

    Parameters
    ----------
    model : str
        Model name, included in the error so the failing config is obvious.
    model_provider : str
        LiteLLM provider prefix, such as ``openai`` for an OpenAI-compatible server.
    api_base : str | None
        ``api_base`` stored on the model config.
    call_args : Mapping[str, object] | None
        Static call arguments. An ``api_base`` here overrides the config field.
    request_args : Mapping[str, object] | None
        Arguments about to be sent. Checked so a per-call override cannot
        redirect a local config at a commercial host.

    Raises
    ------
    LocalOnlyViolationError
        If local-only mode is on and any candidate base is missing or not local.
    """
    bases: list[object] = [api_base]
    if call_args is not None:
        bases.append(call_args.get("api_base"))
    if request_args is not None:
        bases.append(request_args.get("api_base"))
    enforce_local_only(model=model, model_provider=model_provider, api_bases=bases)


def enforce_local_only(
    *,
    model: str,
    model_provider: str,
    api_bases: list[object],
) -> None:
    """Validate every non-empty API base, or fail when none was provided.

    Parameters
    ----------
    model : str
        Model name included in the error.
    model_provider : str
        Provider name included in the error.
    api_bases : list[object]
        Candidate base URLs. Empty values are ignored. If that leaves nothing,
        the call is refused because LiteLLM would otherwise use a commercial
        default such as ``https://api.openai.com``.

    Raises
    ------
    LocalOnlyViolationError
        If local-only mode is on and a base is missing, commercial, or public.
    """
    if not local_only_enabled():
        return

    cleaned = [
        base.strip() for base in api_bases if isinstance(base, str) and base.strip()
    ]
    label = f"{model_provider}/{model}"
    if not cleaned:
        msg = (
            "GRAPHRAG_LOCAL_ONLY is enabled (this is the default). "
            f"Refusing {label} because api_base is missing. "
            "A missing api_base falls through to a paid API such as https://api.openai.com. "
            "Set api_base to a local OpenAI-compatible server, for example "
            "http://127.0.0.1:11434/v1, or set GRAPHRAG_LOCAL_ONLY=false "
            "only when an external API is intentional."
        )
        raise LocalOnlyViolationError(msg)

    for base in cleaned:
        _require_local_base(base, label=label)


def _require_local_base(api_base: str, *, label: str) -> None:
    """Raise unless ``api_base`` points at an allowed local host."""
    host = _hostname(api_base, label=label)
    if _is_commercial_host(host):
        msg = (
            "GRAPHRAG_LOCAL_ONLY is enabled (this is the default). "
            f"Refusing {label} because {api_base!r} (host {host}) is a commercial model API. "
            "This process will not call OpenAI, Azure OpenAI, Anthropic, or other paid "
            "frontier endpoints. Set GRAPHRAG_LOCAL_ONLY=false only if that spend is intentional."
        )
        raise LocalOnlyViolationError(msg)
    if _is_local_host(host):
        return
    msg = (
        "GRAPHRAG_LOCAL_ONLY is enabled (this is the default). "
        f"Refusing {label} because api_base host {host!r} is not local or private. "
        "Use localhost, a private IP, or a Docker service name such as http://ollama:11434/v1. "
        "If this hostname is your own model server, add it to GRAPHRAG_LOCAL_HOSTS. "
        "Set GRAPHRAG_LOCAL_ONLY=false only to allow an external commercial API."
    )
    raise LocalOnlyViolationError(msg)


def _hostname(api_base: str, *, label: str) -> str:
    """Return the lowercase hostname from an http(s) base URL."""
    parsed = urlparse(api_base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        msg = (
            "GRAPHRAG_LOCAL_ONLY is enabled (this is the default). "
            f"Refusing {label} because api_base {api_base!r} is not an http(s) URL with a host. "
            "Example: http://127.0.0.1:11434/v1"
        )
        raise LocalOnlyViolationError(msg)
    return parsed.hostname.lower().rstrip(".")


def _is_commercial_host(host: str) -> bool:
    """Return whether ``host`` is a known paid model API."""
    return any(
        host == suffix or host.endswith("." + suffix)
        for suffix in COMMERCIAL_HOST_SUFFIXES
    )


def _is_local_host(host: str) -> bool:
    """Return whether ``host`` is loopback, private, or an explicit local name."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        return bool(
            address.is_loopback
            or address.is_private
            or address.is_link_local
            or address.is_unspecified
        )
    if host in _ALWAYS_LOCAL_HOSTS or host in _extra_local_hosts():
        return True
    if host.endswith((".local", ".localhost")):
        return True
    # Single-label names are Docker/Kubernetes service DNS, not public APIs.
    return "." not in host


def _extra_local_hosts() -> set[str]:
    """Hosts the operator listed in ``GRAPHRAG_LOCAL_HOSTS``."""
    raw = os.environ.get("GRAPHRAG_LOCAL_HOSTS", "")
    return {item.strip().lower().rstrip(".") for item in raw.split(",") if item.strip()}
