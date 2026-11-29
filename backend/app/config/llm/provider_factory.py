"""Route model calls and bound each provider attempt by the query budget."""

import logging
from functools import lru_cache
from threading import Lock
from time import monotonic
from typing import Any, Literal

from llama_index.core.base.llms.types import LLMMetadata
from llama_index.llms.azure_openai import AzureOpenAI as LlamaIndexAzureOpenAI
from llama_index.llms.openai import OpenAI as LlamaIndexOpenAI
from openai import APIError, AzureOpenAI, OpenAI
from pydantic import PrivateAttr

from app.config.settings import (
    api_key,
    api_version,
    azure_llm_deployment,
    azure_llm_timeout_seconds,
    endpoint,
    env,
    gemini_api_key,
    gemini_base_url,
    gemini_llm_timeout_seconds,
    gemini_model_name,
    ollama_api_key,
    ollama_base_url,
    ollama_llm_timeout_seconds,
    ollama_model_name,
    ollama_vision_model_name,
)
from app.observability.llm_usage import model_trace_input, observe_llm_attempt
from app.observability.tracing import observation
from app.service.query_budget import request_timeout

logger = logging.getLogger(__name__)

_GEMINI_MAX_CONSECUTIVE = 2
_GEMINI_503_COOLDOWN_SECONDS = 60
_gemini_lock = Lock()
_gemini_streak = 0
_gemini_resume_at = 0.0


class EmptyModelResponse(RuntimeError):
    """A provider returned no usable content."""


def _require_content(content: str | None) -> None:
    if not content or not content.strip():
        raise EmptyModelResponse("The model returned no content.")


def _trace_azure_route(prompt_name: str, provider: str, reason: str) -> None:
    with observation(
        f"{prompt_name}.routing",
        input={"preferred_provider": provider, "reason": reason},
    ) as span:
        if span is not None:
            span.update(output={"selected_provider": "azure", "model": azure_llm_deployment})


def _log_fallback(prompt_name: str, provider: str, error: Exception) -> None:
    _trace_azure_route(prompt_name, provider, type(error).__name__)
    logger.warning(
        "LLM fallback prompt=%s provider=%s next_provider=azure error_type=%s",
        prompt_name,
        provider,
        type(error).__name__,
    )


@lru_cache(maxsize=3)
def _sdk_client(provider: str) -> OpenAI:
    if provider == "azure":
        return AzureOpenAI(
            api_key=api_key, api_version=api_version, azure_endpoint=endpoint,
            max_retries=0,
        )
    if provider == "gemini":
        return OpenAI(api_key=gemini_api_key, base_url=gemini_base_url, max_retries=0)
    return OpenAI(api_key=ollama_api_key, base_url=ollama_base_url, max_retries=0)


def _chat_completion(
    provider: Literal["azure", "gemini", "ollama"],
    model: str,
    timeout: float,
    prompt_name: str,
    **kwargs: Any,
) -> Any:
    timeout = request_timeout(timeout, stage=prompt_name)
    trace_input = model_trace_input(kwargs["messages"], prompt_name=prompt_name, timeout=timeout)
    with observe_llm_attempt(prompt_name, provider, model, trace_input=trace_input) as attempt:
        response = _sdk_client(provider).chat.completions.create(
            model=model, timeout=timeout, **kwargs,
        )
        content = response.choices[0].message.content if response.choices else None
        attempt.record_response(prompt_name, response, content)
        if provider == "azure":
            attempt.empty = not (content and content.strip())
        else:
            _require_content(content)
        return response


def chat_completion(
    prompt_name: str, *, prefer_ollama: bool = False, vision: bool = False, **kwargs: Any,
) -> Any:
    """Use the environment's preferred provider for opted-in prompts."""
    if prefer_ollama and env == "PROD":
        if _gemini_available(prompt_name):
            try:
                return _chat_completion(
                    "gemini", gemini_model_name, gemini_llm_timeout_seconds, prompt_name, **kwargs,
                )
            except (APIError, EmptyModelResponse) as error:
                _gemini_fallback(prompt_name, error)
    elif prefer_ollama:
        model = ollama_vision_model_name if vision else ollama_model_name
        try:
            response = _chat_completion(
                "ollama", model, ollama_llm_timeout_seconds, prompt_name, **kwargs,
            )
            return response
        except (APIError, EmptyModelResponse) as error:
            _log_fallback(prompt_name, "ollama", error)
    return _chat_completion(
        "azure", azure_llm_deployment, azure_llm_timeout_seconds, prompt_name, **kwargs,
    )


def _gemini_skip_reason(*, limit_consecutive: bool = False) -> str | None:
    global _gemini_streak
    if not (gemini_api_key and gemini_base_url and gemini_model_name):
        return "gemini_unconfigured"
    with _gemini_lock:
        if monotonic() < _gemini_resume_at:
            return "gemini_503_cooldown"
        if not limit_consecutive:
            return None
        if _gemini_streak >= _GEMINI_MAX_CONSECUTIVE:
            _gemini_streak = 0
            return "gemini_consecutive_call_limit"
        _gemini_streak += 1
        return None


def _gemini_available(prompt_name: str, *, limit_consecutive: bool = False) -> bool:
    skip_reason = _gemini_skip_reason(limit_consecutive=limit_consecutive)
    if skip_reason is None:
        return True
    _trace_azure_route(prompt_name, "gemini", skip_reason)
    return False


def _gemini_fallback(prompt_name: str, error: Exception) -> None:
    global _gemini_resume_at, _gemini_streak
    if getattr(error, "status_code", None) == 503:
        with _gemini_lock:
            _gemini_resume_at = monotonic() + _GEMINI_503_COOLDOWN_SECONDS
            _gemini_streak = 0
    _log_fallback(prompt_name, "gemini", error)


def complete_specialist(prompt_name: str, prompt: str) -> str:
    """Route specialist plan, draft, and review through Gemini with Azure fallback."""
    if _gemini_available(prompt_name, limit_consecutive=True):
        try:
            response = _chat_completion(
                "gemini", gemini_model_name, gemini_llm_timeout_seconds, prompt_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except (APIError, EmptyModelResponse) as error:
            _gemini_fallback(prompt_name, error)
    return get_llama_index_llm(prompt_name=prompt_name).complete(prompt).text


class _CompatibleChat(LlamaIndexOpenAI):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=self.model, is_chat_model=True)


class _RoutedAzureLLM(LlamaIndexAzureOpenAI):
    """Keep LlamaIndex behavior and route simple non-streaming chat calls."""

    _prompt_name: str = PrivateAttr(default="llamaindex")
    _prefer_ollama: bool = PrivateAttr(default=False)

    def _get_model_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        if "timeout" not in kwargs:
            kwargs["timeout"] = request_timeout(azure_llm_timeout_seconds, stage=self._prompt_name)
        return super()._get_model_kwargs(**kwargs)

    def _ollama(self) -> _CompatibleChat:
        return _CompatibleChat(
            model=ollama_model_name, api_key=ollama_api_key, api_base=ollama_base_url,
            timeout=request_timeout(ollama_llm_timeout_seconds, stage=self._prompt_name),
            max_retries=0, reuse_client=False,
            additional_kwargs=self.additional_kwargs,
        )

    def _gemini(self) -> _CompatibleChat:
        return _CompatibleChat(
            model=gemini_model_name, api_key=gemini_api_key, api_base=gemini_base_url,
            timeout=request_timeout(gemini_llm_timeout_seconds, stage=self._prompt_name),
            max_retries=0, reuse_client=False,
            additional_kwargs=self.additional_kwargs,
        )

    def _preferred_provider(self) -> str | None:
        if not self._prefer_ollama:
            return None
        if env == "PROD":
            return "gemini" if _gemini_available(self._prompt_name) else None
        return "ollama"

    def _preferred_fallback(self, provider: str, error: Exception) -> None:
        if provider == "gemini":
            _gemini_fallback(self._prompt_name, error)
        else:
            _log_fallback(self._prompt_name, provider, error)

    def _azure_attempt(self, messages, kwargs):
        timeout = request_timeout(azure_llm_timeout_seconds, stage=self._prompt_name)
        kwargs["timeout"] = timeout
        return observe_llm_attempt(
            self._prompt_name, "azure", self.engine,
            trace_input=model_trace_input(messages, prompt_name=self._prompt_name, timeout=timeout),
        )

    def _chat(self, messages, **kwargs: Any):
        provider = self._preferred_provider()
        if provider:
            try:
                llm = self._gemini() if provider == "gemini" else self._ollama()
                with observe_llm_attempt(
                    self._prompt_name, provider, llm.model,
                    trace_input=model_trace_input(messages, prompt_name=self._prompt_name, timeout=llm.timeout),
                ) as attempt:
                    response = llm.chat(messages, **kwargs)
                    attempt.record_response(self._prompt_name, response.raw, response.message.content)
                    _require_content(response.message.content)
                    return response
            except (APIError, EmptyModelResponse, IndexError) as error:
                self._preferred_fallback(provider, error)
        with self._azure_attempt(messages, kwargs) as attempt:
            response = super()._chat(messages, **kwargs)
            attempt.record_response(self._prompt_name, response.raw, response.message.content)
            attempt.empty = not (response.message.content or "").strip() and not (
                response.message.additional_kwargs.get("tool_calls")
            )
            return response

    async def _achat(self, messages, **kwargs: Any):
        provider = self._preferred_provider()
        if provider:
            try:
                llm = self._gemini() if provider == "gemini" else self._ollama()
                with observe_llm_attempt(
                    self._prompt_name, provider, llm.model,
                    trace_input=model_trace_input(messages, prompt_name=self._prompt_name, timeout=llm.timeout),
                ) as attempt:
                    response = await llm.achat(messages, **kwargs)
                    attempt.record_response(self._prompt_name, response.raw, response.message.content)
                    _require_content(response.message.content)
                    return response
            except (APIError, EmptyModelResponse, IndexError) as error:
                self._preferred_fallback(provider, error)
        with self._azure_attempt(messages, kwargs) as attempt:
            response = await super()._achat(messages, **kwargs)
            attempt.record_response(self._prompt_name, response.raw, response.message.content)
            attempt.empty = not (response.message.content or "").strip() and not (
                response.message.additional_kwargs.get("tool_calls")
            )
            return response


    def _complete(self, prompt: str, **kwargs: Any):
        with self._azure_attempt([{"role": "user", "content": prompt}], kwargs) as attempt:
            response = super()._complete(prompt, **kwargs)
            attempt.record_response(self._prompt_name, response.raw, response.text)
            attempt.empty = not (response.text or "").strip()
            return response

    async def _acomplete(self, prompt: str, **kwargs: Any):
        with self._azure_attempt([{"role": "user", "content": prompt}], kwargs) as attempt:
            response = await super()._acomplete(prompt, **kwargs)
            attempt.record_response(self._prompt_name, response.raw, response.text)
            attempt.empty = not (response.text or "").strip()
            return response


def get_llama_index_llm(
    json_output: bool = True, *, cache: bool = True,
    prompt_name: str = "llamaindex", prefer_ollama: bool = False,
) -> LlamaIndexAzureOpenAI:
    """Return an adapter with a per-call timeout for shared query engines."""
    builder = _cached_llama_index_llm if cache else _build_llama_index_llm
    return builder(json_output, prompt_name, prefer_ollama)


def _build_llama_index_llm(
    json_output: bool, prompt_name: str, prefer_ollama: bool,
) -> _RoutedAzureLLM:
    llm = _RoutedAzureLLM(
        model=azure_llm_deployment, deployment_name=azure_llm_deployment,
        api_key=api_key, azure_endpoint=endpoint, api_version=api_version,
        timeout=azure_llm_timeout_seconds, max_retries=0,
        additional_kwargs={"response_format": {"type": "json_object"}} if json_output else {},
    )
    llm._prompt_name = prompt_name
    llm._prefer_ollama = prefer_ollama
    return llm


_cached_llama_index_llm = lru_cache(maxsize=32)(_build_llama_index_llm)
