import os
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, TypeVar

import httpx
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from mlevolver.recorder import as_int

_T = TypeVar("_T")

DEFAULT_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_BATCH_SIZE = 32

TIMEOUT_MAX_RETRIES = 2
TIMEOUT_BASE_DELAY_SEC = 30.0
TIMEOUT_MAX_DELAY_SEC = 900.0
RATE_LIMIT_BASE_DELAY_SEC = 30.0
RATE_LIMIT_MAX_DELAY_SEC = 900.0
RATE_LIMIT_BUDGET_SEC = 7200.0
OUTAGE_BASE_DELAY_SEC = 60.0
OUTAGE_MAX_DELAY_SEC = 600.0
OUTAGE_BUDGET_SEC = 10800.0

APIS = ("chat", "responses")
MAX_TOKENS_PARAMS = ("max_tokens", "max_completion_tokens")
PROVIDER_ENDPOINTS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    api: str
    reasoning_effort: str | None
    top_p: float | None
    encoding: str
    prompt_overhead: int


PRESETS: dict[str, ModelSpec] = {
    "gpt-oss-120b": ModelSpec("gpt-oss-120b", "chat", "high", 0.7, "o200k_harmony", 74),
    "gpt-6-luna": ModelSpec("gpt-6-luna", "responses", "high", None, "o200k_base", 10),
    "gpt-6-sol": ModelSpec("gpt-6-sol", "responses", "high", None, "o200k_base", 10),
}

ROLE_TEMPERATURE: dict[str, float] = {
    "action_selector": 0.1,
    "skill_picker": 0.1,
    "promoter": 0.1,
    "coder": 0.4,
    "attempt_retrieval": 0.4,
    "skill_writer": 0.3,
    "digest": 0.3,
    "compaction": 0.3,
    "merging": 0.3,
}


class LLMUnavailableError(RuntimeError):
    pass


class ResponseFailedError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _status_code(exc: BaseException) -> Any:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (APITimeoutError, httpx.TimeoutException)):
        return True
    name = type(exc).__name__.lower()
    if "apitimeout" in name or name in {"timeouterror", "readtimeouterror", "connecttimeouterror"}:
        return True
    text = str(exc).lower()
    return "request timed out" in text or "apitimeouterror" in text.replace(" ", "")


def is_rate_limit_error(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError) or _status_code(exc) == 429:
        return True
    text = str(exc).lower()
    if "ratelimiterror" in text.replace("_", "").replace(" ", "").replace("-", ""):
        return True
    return "429" in text and ("budget" in text or "rate" in text)


def is_endpoint_error(exc: BaseException) -> bool:
    if is_timeout_error(exc) or is_rate_limit_error(exc):
        return False
    if isinstance(exc, (APIConnectionError, InternalServerError)):
        return True
    status = _status_code(exc)
    if isinstance(status, int) and 500 <= status <= 599:
        return True
    if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
        return True
    name = type(exc).__name__.lower()
    if name in {"apiconnectionerror", "internalservererror", "connecterror", "readerror",
                "remoteprotocolerror", "connectionerror"}:
        return True
    text = str(exc).lower()
    compact = text.replace("_", "").replace(" ", "").replace("-", "")
    if "connectionerror" in compact or "serverdisconnected" in compact or "internalservererror" in compact:
        return True
    return any(f"error code: {code}" in text for code in ("500", "502", "503", "504"))


def _rate_limit_delay(exc: BaseException, attempt: int) -> float:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            retry_after = float(raw) if raw is not None else None
        except (TypeError, ValueError, AttributeError):
            retry_after = None
        if retry_after is not None and retry_after > 0:
            return min(RATE_LIMIT_MAX_DELAY_SEC, retry_after)
    return min(RATE_LIMIT_MAX_DELAY_SEC, RATE_LIMIT_BASE_DELAY_SEC * (2 ** attempt))


def _log(message: str) -> None:
    print(f"[llm] {message}", flush=True)


def _retry_rate_limit(fn: Callable[[], _T]) -> _T:
    start = time.monotonic()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_rate_limit_error(exc):
                raise
            delay = _rate_limit_delay(exc, attempt)
            elapsed = time.monotonic() - start
            if elapsed + delay >= RATE_LIMIT_BUDGET_SEC:
                raise
            _log(f"rate limited (attempt {attempt + 1}, elapsed {elapsed:.0f}s); sleeping {delay:.0f}s")
            time.sleep(delay)
            attempt += 1


def _retry_timeout(fn: Callable[[], _T]) -> _T:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_timeout_error(exc) or attempt >= TIMEOUT_MAX_RETRIES:
                raise
            delay = min(TIMEOUT_MAX_DELAY_SEC, TIMEOUT_BASE_DELAY_SEC * (2 ** attempt))
            _log(f"request timed out (attempt {attempt + 1}/{TIMEOUT_MAX_RETRIES}); sleeping {delay:.0f}s")
            time.sleep(delay)
            attempt += 1


def _retry_outage(fn: Callable[[], _T]) -> _T:
    start = time.monotonic()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_endpoint_error(exc):
                raise
            elapsed = time.monotonic() - start
            delay = min(OUTAGE_MAX_DELAY_SEC, OUTAGE_BASE_DELAY_SEC * (2 ** attempt))
            if elapsed + delay >= OUTAGE_BUDGET_SEC:
                raise LLMUnavailableError(
                    f"endpoint unreachable for {elapsed:.0f}s ({attempt + 1} attempts); "
                    f"last error: {type(exc).__name__}: {exc}"
                ) from exc
            _log(f"endpoint error {type(exc).__name__} (attempt {attempt + 1}, elapsed {elapsed:.0f}s); "
                 f"sleeping {delay:.0f}s")
            time.sleep(delay)
            attempt += 1


def with_retries(fn: Callable[[], _T]) -> _T:
    return _retry_outage(lambda: _retry_timeout(lambda: _retry_rate_limit(fn)))


def _reasoning_tokens(usage: Any, details_field: str) -> int | None:
    details = getattr(usage, details_field, None) if usage is not None else None
    return as_int(getattr(details, "reasoning_tokens", None)) if details is not None else None


def _visible_text(message: Any) -> tuple[str | None, str | None]:
    raw = getattr(message, "content", None)
    if isinstance(raw, str) and raw.strip():
        return raw, "content"
    for attr in ("reasoning_content", "reasoning"):
        extra = getattr(message, attr, None)
        if isinstance(extra, str) and extra.strip():
            return extra, attr
    return None, None


def _str_field(obj: Any, name: str) -> str | None:
    value = getattr(obj, name, None)
    return value if isinstance(value, str) else None


def _response_input(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            raise TypeError(
                f"Responses API path supports string message content only; message {index} "
                f"(role={role!r}) has content of type {type(content).__name__}"
            )
        items.append({"role": role, "content": content})
    return items


def _response_failure_status(code: str | None, message: str) -> int | None:
    code_text = (code or "").strip()
    if code_text.isdigit():
        return int(code_text)
    code_key = code_text.lower()
    compact = message.lower().replace("_", "").replace(" ", "").replace("-", "")
    if code_key in {"rate_limit_exceeded", "insufficient_quota"} or "ratelimit" in compact or "toomanyrequests" in compact:
        return 429
    if not code_key or code_key == "server_error":
        return 500
    return None


def _response_failed(error: Any) -> ResponseFailedError:
    raw_code = getattr(error, "code", None) if error is not None else None
    code = None if raw_code is None else str(raw_code)
    raw_message = getattr(error, "message", None) if error is not None else None
    message = raw_message if isinstance(raw_message, str) and raw_message else "no error detail"
    status = _response_failure_status(code, message)
    prefix = f"Error code: {status} - " if status is not None else ""
    return ResponseFailedError(f"{prefix}response.failed: code={code!r}: {message}", status_code=status)


def _response_texts(response: Any) -> tuple[str | None, str | None]:
    output = list(getattr(response, "output", None) or [])
    answer = getattr(response, "output_text", None)
    if not isinstance(answer, str):
        pieces: list[str] = []
        for item in output:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", None) or []:
                text = getattr(part, "text", None)
                if getattr(part, "type", None) == "output_text" and isinstance(text, str):
                    pieces.append(text)
        answer = "".join(pieces)
    summaries: list[str] = []
    for item in output:
        if getattr(item, "type", None) != "reasoning":
            continue
        for part in getattr(item, "summary", None) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                summaries.append(text)
    return (answer or None), ("\n\n".join(summaries) or None)


def _read_response(response: Any) -> Any:
    if getattr(response, "status", None) == "failed":
        raise _response_failed(getattr(response, "error", None))
    return response


def _incomplete_reason(response: Any) -> str | None:
    if getattr(response, "status", None) != "incomplete":
        return None
    reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
    return reason if isinstance(reason, str) and reason else None


def resolve_model_spec(model_id: str, *, default_api: str = "chat") -> ModelSpec:
    key = (model_id or "").strip().lower()
    preset = PRESETS.get(key) or PRESETS.get(key.rsplit("/", 1)[-1])
    api = _env("LLM_API")
    if api is not None:
        api = api.lower()
        if api not in APIS:
            raise ValueError(f"LLM_API must be one of {list(APIS)}, got {api!r}")
    if preset is None:
        api = api or default_api
        spec = ModelSpec(model_id, api, None, 0.7 if api == "chat" else None, "o200k_base", 0)
    else:
        spec = replace(preset, api=api or preset.api)
    effort = _env("LLM_REASONING_EFFORT")
    tokenizer = _env("LLM_TOKENIZER")
    overhead = _env("LLM_PROMPT_OVERHEAD_TOKENS")
    return replace(
        spec,
        reasoning_effort=effort if effort is not None else spec.reasoning_effort,
        encoding=tokenizer if tokenizer is not None else spec.encoding,
        prompt_overhead=int(overhead) if overhead is not None else spec.prompt_overhead,
    )


class LLMClient:
    def __init__(
        self,
        model_id: str,
        spec: ModelSpec,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens_param: str = "max_tokens",
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_base_url: str | None = None,
        embed_api_key: str | None = None,
    ) -> None:
        if spec.api not in APIS:
            raise ValueError(f"unknown api {spec.api!r}; expected one of {list(APIS)}")
        if max_tokens_param not in MAX_TOKENS_PARAMS:
            raise ValueError(f"max_tokens_param must be one of {list(MAX_TOKENS_PARAMS)}")
        self.model_id = model_id
        self.spec = spec
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens_param = max_tokens_param
        self.embed_model = embed_model
        self.embed_base_url = embed_base_url if embed_base_url is not None else base_url
        self.embed_api_key = embed_api_key if embed_api_key is not None else api_key

    def _client(self, base_url: str | None, api_key: str | None, timeout: float) -> Any:
        return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def chat_params(self, messages: list[dict[str, Any]], *, role: str, max_tokens: int) -> dict[str, Any]:
        temperature = ROLE_TEMPERATURE[role]
        if self.spec.api == "responses":
            request: dict[str, Any] = {
                "model": self.model_id,
                "input": _response_input(messages),
                "max_output_tokens": max_tokens,
            }
            if self.spec.reasoning_effort is not None:
                request["reasoning"] = {"effort": self.spec.reasoning_effort, "summary": "auto"}
            request["store"] = False
            return request
        params: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            self.max_tokens_param: max_tokens,
            "temperature": temperature,
        }
        if self.spec.top_p is not None:
            params["top_p"] = self.spec.top_p
        if self.spec.reasoning_effort is not None:
            params["reasoning_effort"] = self.spec.reasoning_effort
        return params

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        max_tokens: int,
        timeout: float,
    ) -> tuple[str | None, int | None, dict[str, Any]]:
        params = self.chat_params(messages, role=role, max_tokens=max_tokens)
        client = self._client(self.base_url, self.api_key, timeout)
        if self.spec.api == "responses":
            response = with_retries(lambda: _read_response(client.responses.create(**params)))
            return self._parse_response(response)
        response = with_retries(lambda: client.chat.completions.create(**params))
        return self._parse_chat(response)

    def _parse_chat(self, response: Any) -> tuple[str | None, int | None, dict[str, Any]]:
        choice = response.choices[0]
        message = choice.message
        text, field = _visible_text(message)
        usage = getattr(response, "usage", None)
        completion = as_int(getattr(usage, "completion_tokens", None))
        meta: dict[str, Any] = {
            "assistant_content_field": field or "none",
            "assistant_content": _str_field(message, "content"),
            "assistant_reasoning": _str_field(message, "reasoning") or _str_field(message, "reasoning_content"),
            "model_id": self.model_id,
            "api": "chat",
            "prompt_tokens_est": as_int(getattr(usage, "prompt_tokens", None)),
            "completion_tokens_est": completion,
            "total_tokens_est": as_int(getattr(usage, "total_tokens", None)),
            "reasoning_tokens": _reasoning_tokens(usage, "completion_tokens_details"),
            "incomplete_reason": None,
            "finish_reason": getattr(choice, "finish_reason", None),
        }
        return text, completion, meta

    def _parse_response(self, response: Any) -> tuple[str | None, int | None, dict[str, Any]]:
        answer, summary = _response_texts(response)
        content = answer if isinstance(answer, str) and answer.strip() else None
        usage = getattr(response, "usage", None)
        input_tokens = as_int(getattr(usage, "input_tokens", None))
        output_tokens = as_int(getattr(usage, "output_tokens", None))
        total_tokens = as_int(getattr(usage, "total_tokens", None))
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        meta: dict[str, Any] = {
            "assistant_content_field": "content" if content is not None else "none",
            "assistant_content": answer,
            "assistant_reasoning": summary,
            "model_id": self.model_id,
            "api": "responses",
            "prompt_tokens_est": input_tokens,
            "completion_tokens_est": output_tokens,
            "total_tokens_est": total_tokens,
            "reasoning_tokens": _reasoning_tokens(usage, "output_tokens_details"),
            "incomplete_reason": _incomplete_reason(response),
            "finish_reason": None,
        }
        return content, output_tokens, meta

    def embed(self, texts: list[str], *, timeout: float) -> list[list[float]]:
        if not texts:
            return []
        client = self._client(self.embed_base_url, self.embed_api_key, timeout)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            chunk = list(texts[start:start + EMBED_BATCH_SIZE])
            response = with_retries(lambda chunk=chunk: client.embeddings.create(model=self.embed_model, input=chunk))
            ordered = sorted(response.data, key=lambda item: int(getattr(item, "index", 0)))
            vectors.extend(list(item.embedding) for item in ordered)
        return vectors


def client_from_env() -> LLMClient:
    model_id = _env("LLM_MODEL")
    if model_id is None:
        raise ValueError("LLM_MODEL is not set")
    provider = (_env("LLM_PROVIDER") or "").lower()
    base_url = _env("LLM_BASE_URL")
    key_var = "OPENAI_API_KEY"
    if provider in PROVIDER_ENDPOINTS:
        default_url, key_var = PROVIDER_ENDPOINTS[provider]
        base_url = base_url or default_url
    elif provider == "custom":
        if base_url is None:
            raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=custom")
        key_var = "LLM_API_KEY"
    elif provider:
        choices = ", ".join((*PROVIDER_ENDPOINTS, "custom"))
        raise ValueError(f"LLM_PROVIDER must be one of {choices}, got {provider!r}")
    api_key = _env("LLM_API_KEY") or _env(key_var)
    if api_key is None:
        keys = key_var if key_var == "LLM_API_KEY" else f"LLM_API_KEY or {key_var}"
        raise ValueError(f"Set {keys} to configure the LLM endpoint")
    return LLMClient(
        model_id,
        resolve_model_spec(model_id, default_api="responses" if provider == "openai" else "chat"),
        base_url=base_url,
        api_key=api_key,
        max_tokens_param=_env("LLM_MAX_TOKENS_PARAM") or "max_tokens",
        embed_model=_env("EMBED_MODEL") or DEFAULT_EMBED_MODEL,
        embed_base_url=_env("EMBED_BASE_URL"),
        embed_api_key=_env("EMBED_API_KEY"),
    )
