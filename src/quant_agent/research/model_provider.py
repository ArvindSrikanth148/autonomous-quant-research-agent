"""Configuration boundary for supported chat model providers.

Gemini quota accounting is intentionally conservative and local to this repository.
It estimates input tokens from serialized prompts; Google's authoritative quota is
still project-wide and may include requests made elsewhere.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler


class ProviderConfigurationError(ValueError):
    """Raised when the selected inference provider is not configured."""


class GeminiQuotaExceeded(RuntimeError):
    """Raised before inference when the local conservative budget is exhausted."""


class GeminiRequestBudget(BaseCallbackHandler):
    """Persist attempted Gemini requests, estimated input tokens, and 429 blocks."""

    raise_error = True

    def __init__(
        self,
        database: str | Path,
        *,
        requests_per_minute: int = 5,
        requests_per_day: int = 20,
        input_tokens_per_minute: int = 250_000,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if min(requests_per_minute, requests_per_day, input_tokens_per_minute) <= 0:
            raise ValueError("Gemini quota limits must be positive integers")
        self.database = Path(database)
        self.requests_per_minute = requests_per_minute
        self.requests_per_day = requests_per_day
        self.input_tokens_per_minute = input_tokens_per_minute
        self._sleep = sleeper
        self._lock = threading.Lock()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS gemini_requests ("
                "id INTEGER PRIMARY KEY, requested_at REAL NOT NULL, quota_day TEXT NOT NULL, "
                "estimated_input_tokens INTEGER NOT NULL, blocked_day TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=30, isolation_level="IMMEDIATE")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _quota_day(now: datetime) -> str:
        return now.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()

    @staticmethod
    def _estimate_tokens(serialized: Any) -> int:
        # Conservative character estimate; this is not Google's tokenizer.
        return max(1, (len(str(serialized)) + 2) // 3)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any
    ) -> None:
        estimate = self._estimate_tokens(messages)
        if estimate > self.input_tokens_per_minute:
            raise GeminiQuotaExceeded(
                "One prompt exceeds the configured estimated input-tokens-per-minute budget"
            )
        while True:
            now = self._now()
            day = self._quota_day(now)
            cutoff = now.timestamp() - 60
            wait_seconds = 0.0
            with self._lock, self._connect() as connection:
                connection.execute("DELETE FROM gemini_requests WHERE quota_day <> ?", (day,))
                blocked = connection.execute(
                    "SELECT 1 FROM gemini_requests WHERE blocked_day=? LIMIT 1", (day,)
                ).fetchone()
                if blocked:
                    raise GeminiQuotaExceeded(
                        "Gemini quota was exhausted earlier today; inference is blocked"
                    )
                rpd = connection.execute(
                    "SELECT COUNT(*) FROM gemini_requests WHERE quota_day=?", (day,)
                ).fetchone()[0]
                if rpd >= self.requests_per_day:
                    raise GeminiQuotaExceeded(
                        "Gemini local requests-per-day budget is exhausted"
                    )
                events = connection.execute(
                    "SELECT requested_at,estimated_input_tokens FROM gemini_requests "
                    "WHERE requested_at>=? ORDER BY requested_at,id",
                    (cutoff,),
                ).fetchall()
                rpm = len(events)
                tpm = sum(event[1] for event in events)
                if rpm < self.requests_per_minute and tpm + estimate <= self.input_tokens_per_minute:
                    # Reserve before network I/O; failures still count as attempts.
                    connection.execute(
                        "INSERT INTO gemini_requests(requested_at,quota_day,estimated_input_tokens) "
                        "VALUES(?,?,?)",
                        (now.timestamp(), day, estimate),
                    )
                    return
                if rpm >= self.requests_per_minute:
                    wait_seconds = max(wait_seconds, events[0][0] + 60 - now.timestamp())
                if tpm + estimate > self.input_tokens_per_minute:
                    tokens_to_expire = tpm + estimate - self.input_tokens_per_minute
                    expired_tokens = 0
                    for event_time, event_tokens in events:
                        expired_tokens += event_tokens
                        if expired_tokens >= tokens_to_expire:
                            wait_seconds = max(
                                wait_seconds, event_time + 60 - now.timestamp()
                            )
                            break
            # Release locks before waiting, then recheck every limit atomically.
            self._sleep(max(wait_seconds, 0.05) + 0.01)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        message = str(error).lower()
        if "429" not in message and "resource_exhausted" not in message and "quota" not in message:
            return
        day = self._quota_day(self._now())
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE gemini_requests SET blocked_day=? "
                "WHERE id=(SELECT MAX(id) FROM gemini_requests)",
                (day,),
            )


def create_chat_model(
    *,
    provider: str | None = None,
    model: str | None = None,
    quota_database: str | Path | None = None,
    seed: int = 42,
    num_ctx: int | None = None,
    num_predict: int = 1200,
    reasoning: bool = False,
) -> Any:
    """Build one configured model for planning, interpretation, and synthesis."""
    selected = (provider or os.environ.get("LLM_PROVIDER", "ollama")).strip().lower()
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model or os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
            base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            temperature=0,
            seed=seed,
            reasoning=reasoning,
            num_predict=num_predict,
            keep_alive="5m",
            **({"num_ctx": num_ctx} if num_ctx is not None else {}),
            client_kwargs={"timeout": 1800},
        )
    if selected != "gemini":
        raise ProviderConfigurationError("LLM_PROVIDER must be 'ollama' or 'gemini'")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ProviderConfigurationError(
            "LLM_PROVIDER=gemini requires GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in the local environment"
        )
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ProviderConfigurationError(
            "Gemini provider requires the optional 'langchain-google-genai' package; "
            "install project dependencies"
        ) from exc
    db = Path(
        quota_database or os.environ.get("GEMINI_QUOTA_DB", ".local_runs/gemini_quota.sqlite")
    )
    budget = GeminiRequestBudget(
        db,
        requests_per_minute=int(os.environ.get("GEMINI_REQUESTS_PER_MINUTE", "5")),
        requests_per_day=int(os.environ.get("GEMINI_REQUESTS_PER_DAY", "20")),
        input_tokens_per_minute=int(os.environ.get("GEMINI_INPUT_TOKENS_PER_MINUTE", "250000")),
    )
    google_model = ChatGoogleGenerativeAI(
        model=model or os.environ.get("GEMINI_MODEL", "gemini-3.6-flash"),
        api_key=api_key,
        vertexai=False,
        temperature=0,
        thinking_level="low",
        max_output_tokens=num_predict,
        # Current integration maps max_retries to total attempts; 1 means one request.
        max_retries=1,
        timeout=1800,
        callbacks=[budget],
    )
    return GeminiStructuredOutputAdapter(google_model)


_GEMINI_UNENFORCED_SCHEMA_KEYS = {
    "minLength",
    "maxLength",
    "pattern",
    "default",
    "minProperties",
    "maxProperties",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "min_items",
    "max_items",
    "min_length",
    "max_length",
    "min_properties",
    "max_properties",
    "unique_items",
    "min_contains",
    "max_contains",
}


def adapt_gemini_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copy JSON Schema while omitting constraints Gemini documents as unenforced.

    The canonical Pydantic model and compiler validation are not changed. This only
    controls provider-side constrained decoding; those constraints are checked again
    locally against the original schema/model after generation.
    """

    subschema_maps = {"properties", "$defs", "definitions", "patternProperties"}
    subschema_values = {
        "items", "additionalProperties", "not", "if", "then", "else", "contains"
    }
    subschema_lists = {"prefixItems", "allOf", "anyOf", "oneOf"}

    def visit_schema(node: Any) -> Any:
        if isinstance(node, list):
            return [visit_schema(item) for item in node]
        if not isinstance(node, dict):
            return node
        adapted: dict[str, Any] = {}
        for key, value in node.items():
            if key in _GEMINI_UNENFORCED_SCHEMA_KEYS:
                continue
            if key in subschema_maps and isinstance(value, dict):
                # Mapping keys here are schema/property names, never keywords.
                adapted[key] = {name: visit_schema(child) for name, child in value.items()}
            elif key in subschema_values:
                adapted[key] = visit_schema(value)
            elif key in subschema_lists and isinstance(value, list):
                adapted[key] = [visit_schema(child) for child in value]
            else:
                # required/enum/examples/const values are data, not schema nodes.
                adapted[key] = value
        return adapted

    return visit_schema(schema)


class GeminiStructuredOutputAdapter:
    """Provider-local schema adaptation with original Pydantic validation."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.last_provider_schema: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def with_structured_output(
        self, schema: Any, *, method: str = "json_schema", include_raw: bool = False, **kwargs: Any
    ) -> Any:
        from langchain_core.runnables import RunnableLambda

        canonical_model = (
            schema if isinstance(schema, type) and hasattr(schema, "model_validate") else None
        )
        original_schema = schema.model_json_schema() if canonical_model is not None else schema
        provider_schema = (
            adapt_gemini_json_schema(original_schema)
            if isinstance(original_schema, dict)
            else original_schema
        )
        self.last_provider_schema = provider_schema
        raw_runnable = self._model.with_structured_output(
            provider_schema, method=method, include_raw=True, **kwargs
        )

        def validate_response(response: Any) -> Any:
            if not isinstance(response, dict) or set(response) != {
                "raw",
                "parsed",
                "parsing_error",
            }:
                raise ValueError("Gemini structured response envelope is malformed")
            result = dict(response)
            parsing_error = response["parsing_error"]
            if parsing_error is not None:
                if include_raw:
                    return result
                raise parsing_error
            parsed = response["parsed"]
            if parsed is None:
                error = ValueError("Gemini structured output returned no parsed object")
                if include_raw:
                    result["parsing_error"] = error
                    return result
                raise error
            try:
                if canonical_model is not None:
                    parsed = canonical_model.model_validate(parsed)
            except Exception as exc:
                if include_raw:
                    result["parsed"] = None
                    result["parsing_error"] = exc
                    return result
                raise
            return {**result, "parsed": parsed} if include_raw else parsed

        return raw_runnable | RunnableLambda(validate_response)
