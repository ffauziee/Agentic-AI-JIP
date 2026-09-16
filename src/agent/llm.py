"""LLM provider factory.

The provider is pluggable so that development can run against a cloud model
(e.g. DeepSeek) while the final artifact runs the model locally via Ollama, as
required by the manuscript-confidentiality constraint.
"""

from __future__ import annotations

from typing import Any, Literal, cast

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from .config import settings

StructuredMethod = Literal["function_calling", "json_mode", "json_schema"]

_SUPPORTED_METHODS: tuple[str, ...] = ("function_calling", "json_mode", "json_schema")


def _api_key() -> SecretStr | None:
    """Return the API key as a ``SecretStr`` or ``None`` when empty."""
    value = settings.llm_api_key.get_secret_value()
    if not value:
        return None
    return settings.llm_api_key

def get_chat_model() -> BaseChatModel:
    """Return a chat model according to ``settings.llm_provider``."""
    provider = settings.llm_provider.lower()

    if provider == "deepseek":
        return ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=_api_key(),
            temperature=settings.llm_temperature,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def resolve_structured_method() -> StructuredMethod:
    """Resolve the structured-output method for the configured provider.

    LangChain defaults to ``json_schema``, which DeepSeek rejects, and DeepSeek's
    thinking mode rejects forced tool choice (``function_calling``). DeepSeek
    therefore uses ``json_mode``. Override with ``LLM_STRUCTURED_METHOD``.
    """
    method = settings.llm_structured_method
    if method == "auto":
        return "json_mode" if settings.llm_provider.lower() == "deepseek" else "json_schema"
    if method in _SUPPORTED_METHODS:
        return cast(StructuredMethod, method)
    raise ValueError(
        f"Unsupported LLM_STRUCTURED_METHOD: {method}. "
        f"Use one of {_SUPPORTED_METHODS} or 'auto'."
    )


def get_structured_runnable(schema: type[BaseModel]) -> Any:
    """Return a runnable that yields instances of ``schema``.

    ``json_mode`` requires the word "json" to appear in the prompt, which the
    prompt templates guarantee.
    """
    model = get_chat_model()
    return model.with_structured_output(schema, method=resolve_structured_method())
