"""Configuration boundary for supported chat model providers.

Gemini quota accounting is intentionally conservative and local to this repository.
It estimates input tokens from serialized prompts; Google's authoritative quota is
still project-wide and may include requests made elsewhere.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler


class ProviderConfigurationError(ValueError):
    """Raised when the selected inference provider is not configured."""


class GroqUsageLedger(BaseCallbackHandler):
    """Collect provider-reported token totals without retaining prompt or response text."""

    def __init__(self) -> None:
        self.attempts = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.reported_usage = False
        self._seen_responses: set[int] = set()

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any
    ) -> None:
        self.attempts += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        token_usage = getattr(response, "llm_output", None) or {}
        token_usage = token_usage.get("token_usage", {}) if isinstance(token_usage, dict) else {}
        if not token_usage:
            for generation_group in getattr(response, "generations", []):
                for generation in generation_group:
                    metadata = getattr(generation, "message", None)
                    metadata = getattr(metadata, "usage_metadata", None)
                    if isinstance(metadata, dict):
                        token_usage = {
                            "prompt_tokens": metadata.get("input_tokens", 0),
                            "completion_tokens": metadata.get("output_tokens", 0),
                            "total_tokens": metadata.get("total_tokens", 0),
                        }
                        break
                if token_usage:
                    break
        if not isinstance(token_usage, dict):
            return
        identity = id(response)
        if identity in self._seen_responses:
            return
        self._seen_responses.add(identity)
        self.input_tokens += int(token_usage.get("prompt_tokens", 0) or 0)
        self.output_tokens += int(token_usage.get("completion_tokens", 0) or 0)
        self.total_tokens += int(token_usage.get("total_tokens", 0) or 0)

    def record_usage(self, usage: dict[str, Any]) -> None:
        """Add provider-reported usage from the raw synchronous HTTP response."""
        self.reported_usage = True
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        total = int(usage.get("total_tokens", prompt + completion) or 0)
        self.input_tokens += prompt
        self.output_tokens += completion
        self.total_tokens += total


class GroqProviderError(RuntimeError):
    """A single non-retried Groq HTTP request failed at a known stage."""


class GroqHTTPStructuredModel:
    """Synchronous single-request Groq adapter with durable pre-parse traces."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        num_predict: int,
        usage: GroqUsageLedger,
        budget: GroqTaskBudget,
    ) -> None:
        import httpx
        from langchain_core.runnables import RunnableLambda

        self._httpx = httpx
        self._runnable_lambda = RunnableLambda
        self.api_key = api_key
        self.model = model
        self.num_predict = num_predict
        self.usage = usage
        self.budget = budget

    @staticmethod
    def _messages(value: Any) -> list[dict[str, str]]:
        from langchain_core.messages import BaseMessage

        if hasattr(value, "to_messages"):
            value = value.to_messages()
        if not isinstance(value, (list, tuple)):
            raise TypeError("Groq structured requests require a message sequence")
        result = []
        for message in value:
            if isinstance(message, BaseMessage):
                role = (
                    "assistant"
                    if message.type == "ai"
                    else "system"
                    if message.type == "system"
                    else "user"
                )
                content = message.content
            elif isinstance(message, dict):
                role, content = message.get("role"), message.get("content")
            elif isinstance(message, (tuple, list)) and len(message) == 2:
                role, content = message
                role = {"human": "user", "ai": "assistant"}.get(str(role), str(role))
            else:
                raise TypeError("unsupported chat message representation")
            if not isinstance(content, str):
                raise TypeError("provider message content must be plain text")
            result.append({"role": role, "content": content})
        return result

    def with_structured_output(
        self, schema: Any, *, method: str = "json_schema", include_raw: bool = False, **kwargs: Any
    ) -> Any:
        from langchain_core.messages import AIMessage
        from pydantic import BaseModel

        from quant_agent.research.provider_design import (
            provider_to_canonical,
            research_design_provider_schema,
        )
        from quant_agent.schemas.research_design import ResearchDesign

        if method != "json_schema":
            raise ValueError("Groq supports only the configured strict JSON schema method")
        model_type = schema if isinstance(schema, type) and issubclass(schema, BaseModel) else None
        schema_name = (
            model_type.__name__
            if model_type
            else schema.get("title", "StructuredResponse")
            if isinstance(schema, dict)
            else "StructuredResponse"
        )[:64]
        if model_type is ResearchDesign:
            provider_schema = research_design_provider_schema()
        else:
            provider_schema = model_type.model_json_schema() if model_type else schema
            if _is_compact_interpreter_schema(provider_schema):
                provider_schema = _compact_interpreter_wire_schema(provider_schema)
            provider_schema = _strict_groq_schema(provider_schema)
        request_schema = {"name": schema_name, "strict": True, "schema": provider_schema}

        def invoke(messages: Any, config: Any = None) -> Any:
            normalized = self._messages(messages)
            payload = {
                "model": self.model,
                "messages": normalized,
                "temperature": 0,
                "max_completion_tokens": self.budget.max_completion_tokens,
                "reasoning_effort": "medium",
                "response_format": {"type": "json_schema", "json_schema": request_schema},
                "stream": False,
            }
            system_text = " ".join(
                item["content"] for item in normalized if item["role"] == "system"
            ).lower()
            properties = (
                provider_schema.get("properties", {}) if isinstance(provider_schema, dict) else {}
            )
            if model_type is ResearchDesign:
                purpose = (
                    "operational_correction"
                    if "operational researchdesign correction" in system_text
                    else "research_design"
                )
            elif schema_name == "LLM2AScientificInterpretation":
                purpose = "scientific_interpretation"
            elif schema_name == "LLM2BResearchStrategyDecision":
                purpose = "research_strategy"
            elif "decision" in properties:
                purpose = "interpretation"
            elif "verdict" in properties:
                purpose = "final_synthesis"
            else:
                purpose = "structured_response"
            profile = {
                # Preserve generation room on follow-up prompts while leaving a
                # 2,500-token minimum above the earlier restrictive 2,100 ceiling.
                "research_design": (4000, 2500),
                "operational_correction": (2000, 1400),
                "interpretation": (3600, 2700),
                "scientific_interpretation": (2800, 1800),
                "research_strategy": (1800, 1000),
                "final_synthesis": (3000, 2200),
                "structured_response": (3000, 2000),
            }
            desired_completion, minimum_completion = profile[purpose]
            payload["max_completion_tokens"] = min(desired_completion, self.num_predict)
            allocation = self.budget.reserve_request(
                payload,
                purpose=purpose,
                desired_completion=payload["max_completion_tokens"],
                minimum_completion=minimum_completion,
                model_max_completion=65_536,
            )
            payload["max_completion_tokens"] = allocation["configured_completion_tokens"]
            trace_dir = Path(
                os.environ.get("QUANT_AGENT_PROVIDER_TRACE_DIR", ".local_runs/provider_traces")
            )
            trace_dir.mkdir(parents=True, exist_ok=True)
            index = len(list(trace_dir.glob("request-*.json"))) + 1
            stem = trace_dir / f"request-{index:02d}"
            # The exact request body is durable before the HTTP request is attempted.
            stem.with_suffix(".json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            budget_path = trace_dir / f"allocation-{index:02d}.json"
            budget_path.write_text(json.dumps(allocation, indent=2), encoding="utf-8")
            self.usage.attempts += 1
            try:
                response = self._httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=180,
                )
            except Exception as exc:
                (trace_dir / f"response-{index:02d}.json").write_text(
                    json.dumps(
                        {"transport_error": f"{type(exc).__name__}: {exc}", "status": None},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                allocation["transport_error"] = f"{type(exc).__name__}: {exc}"
                budget_path.write_text(json.dumps(allocation, indent=2), encoding="utf-8")
                raise GroqProviderError(
                    f"Groq transport failed: {type(exc).__name__}: {exc}"
                ) from exc
            body = response.text
            headers = {
                k: v
                for k, v in response.headers.items()
                if k.lower().startswith("x-ratelimit-") or k.lower() in {"retry-after", "cf-ray"}
            }
            # Persist the provider's raw response before parsing or validation. This
            # keeps failed and malformed responses available for offline diagnosis.
            (trace_dir / f"response-{index:02d}.json").write_text(
                json.dumps(
                    {"status": response.status_code, "headers": headers, "raw_body": body},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            try:
                envelope = response.json()
            except Exception as exc:
                self.budget.record_response(
                    allocation, status=response.status_code, headers=headers, usage=None
                )
                budget_path.write_text(json.dumps(allocation, indent=2), encoding="utf-8")
                raise GroqProviderError(
                    f"Groq returned malformed JSON (HTTP {response.status_code})"
                ) from exc
            usage_data = envelope.get("usage", {}) if isinstance(envelope, dict) else {}
            self.budget.record_response(
                allocation,
                status=response.status_code,
                headers=headers,
                usage=usage_data if usage_data else None,
            )
            budget_path.write_text(json.dumps(allocation, indent=2), encoding="utf-8")
            usage_data = envelope.get("usage", {}) if isinstance(envelope, dict) else {}
            if isinstance(usage_data, dict) and usage_data:
                self.usage.record_usage(usage_data)
            if response.status_code == 429:
                raise GroqProviderError(
                    "Groq reported rate-limit or quota exhaustion; stopping without retry"
                )
            if response.status_code < 200 or response.status_code >= 300:
                error = envelope.get("error", {}) if isinstance(envelope, dict) else {}
                message = error.get("message", "provider request failed")
                raise GroqProviderError(f"Groq HTTP {response.status_code}: {message}")
            choices = envelope.get("choices") or []
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise GroqProviderError("Groq response omitted choices[0].message")
            message = choices[0]["message"]
            content = message.get("content")
            if not isinstance(content, str) or not content:
                raise GroqProviderError("Groq structured response has no content")
            finish = choices[0].get("finish_reason")
            raw_message = AIMessage(
                content=content,
                response_metadata={"finish_reason": finish, "http_status": response.status_code},
            )
            parsing_error = None
            try:
                parsed = json.loads(content)
                if model_type is ResearchDesign:
                    parsed = provider_to_canonical(parsed)
                elif model_type is not None:
                    parsed = model_type.model_validate(parsed)
                elif _is_compact_interpreter_schema(schema):
                    parsed = _compact_interpreter_canonical_payload(parsed)
            except Exception as exc:
                parsed, parsing_error = None, exc
            if finish == "length":
                parsed = None
                parsing_error = GroqProviderError(
                    "provider output was truncated because the completion token limit was reached"
                )
            result = {"raw": raw_message, "parsed": parsed, "parsing_error": parsing_error}
            if include_raw:
                return result
            if result["parsing_error"] is not None:
                raise result["parsing_error"]
            return parsed

        return self._runnable_lambda(invoke)


def _strict_groq_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Apply strict-object requirements while retaining every declared property."""
    adapted = json.loads(json.dumps(schema))
    drop = {
        "title",
        "description",
        "default",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
        "format",
        "ge",
        "le",
    }

    def visit(node: Any, property_map: bool = False) -> None:
        if isinstance(node, dict):
            if property_map:
                for child in node.values():
                    visit(child)
                return
            if "const" in node:
                node["enum"] = [node.pop("const")]
            for key in list(node):
                if key in drop:
                    node.pop(key)
            if node.get("type") == "object" and isinstance(node.get("properties"), dict):
                props = node["properties"]
                node["required"] = list(props)
                node["additionalProperties"] = False
                visit(props, True)
            for key, child in list(node.items()):
                if key != "properties":
                    visit(child)
            branches = node.get("anyOf")
            if isinstance(branches, list):
                types = {b.get("type") for b in branches if isinstance(b, dict)}
                if "integer" in types and "number" in types:
                    node["anyOf"] = [
                        b
                        for b in branches
                        if not (isinstance(b, dict) and b.get("type") == "integer")
                    ]
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(adapted)
    return adapted


def _is_compact_interpreter_schema(schema: Any) -> bool:
    return isinstance(schema, dict) and "_LLMInterpretationFinding" in schema.get("$defs", {})


def _compact_interpreter_wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Represent the one dynamic metrics map as strict named scalar entries."""
    adapted = json.loads(json.dumps(schema))
    adapted["$defs"]["GroqMetricEntry"] = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "value": {
                "anyOf": [
                    {"type": "number"},
                    {"type": "string"},
                    {"type": "boolean"},
                    {"type": "null"},
                ]
            },
        },
        "required": ["name", "value"],
        "additionalProperties": False,
    }
    finding = adapted["$defs"]["_LLMInterpretationFinding"]
    finding["properties"]["metrics"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/GroqMetricEntry"},
    }
    return adapted


def _compact_interpreter_canonical_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    data = json.loads(json.dumps(payload))
    for finding in data.get("established_findings", []):
        rows = finding.get("metrics", [])
        if not isinstance(rows, list):
            raise ValueError("provider interpreter metrics must be a named-entry array")
        metrics: dict[str, Any] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"name", "value"}:
                raise ValueError("provider metric entries must contain exactly name and value")
            if not isinstance(row["name"], str) or row["name"] in metrics:
                raise ValueError("provider metric names must be unique strings")
            metrics[row["name"]] = row["value"]
        finding["metrics"] = metrics
    return data


class GroqTaskBudget(BaseCallbackHandler):
    """Request-aware Groq output allocation, pacing and task reservation limits."""

    raise_error = True

    def __init__(
        self,
        *,
        max_attempts: int = 10,
        max_reserved_tokens: int = 70_000,
        max_completion_tokens: int = 4000,
        tokens_per_minute: int = 8000,
        minimum_interval_seconds: float = 65.0,
        estimate_tokens_per_byte: float = 0.24064036656236032,
        input_safety_fraction: float = 0.08,
        minimum_input_margin: int = 300,
        protected_future_tokens: int = 15_000,
        on_wait: Callable[[float, str], None] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_attempts = max_attempts
        self.max_reserved_tokens = max_reserved_tokens
        self.max_completion_tokens = max_completion_tokens
        self.tokens_per_minute = tokens_per_minute
        self.minimum_interval_seconds = minimum_interval_seconds
        self.estimate_tokens_per_byte = estimate_tokens_per_byte
        self.input_safety_fraction = input_safety_fraction
        self.minimum_input_margin = minimum_input_margin
        self.protected_future_tokens = protected_future_tokens
        self.on_wait = on_wait
        self._sleep = sleeper
        self._clock = clock
        self.attempts = 0
        self.reserved_tokens = 0
        self.last_attempt_at: float | None = None
        self.allocations: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def reserve_request(
        self,
        request_payload: dict[str, Any],
        *,
        purpose: str,
        desired_completion: int,
        minimum_completion: int,
        model_max_completion: int,
    ) -> dict[str, Any]:
        """Allocate output from exact serialized request size before sending it."""
        serialized = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":"))
        request_bytes = len(serialized.encode("utf-8"))
        estimated_input = math.ceil(request_bytes * self.estimate_tokens_per_byte)
        margin = max(
            self.minimum_input_margin, math.ceil(estimated_input * self.input_safety_fraction)
        )
        tpm_completion = self.tokens_per_minute - estimated_input - margin
        completion = min(desired_completion, model_max_completion, tpm_completion)
        if completion < minimum_completion:
            raise ProviderConfigurationError(
                f"{purpose} request cannot safely reserve its minimum completion: "
                f"estimated_input={estimated_input}, margin={margin}, "
                f"completion_available={max(tpm_completion, 0)}, "
                f"minimum_required={minimum_completion}, tpm={self.tokens_per_minute}"
            )
        reservation = estimated_input + margin + completion
        future_reserve = 0 if purpose == "final_synthesis" else self.protected_future_tokens
        while True:
            wait = 0.0
            with self._lock:
                if self.attempts >= self.max_attempts:
                    raise ProviderConfigurationError(
                        "the configured live inference-attempt budget is exhausted"
                    )
                if self.reserved_tokens + reservation + future_reserve > self.max_reserved_tokens:
                    raise ProviderConfigurationError(
                        "the configured task-token budget cannot fund this request and its "
                        "protected future interpretation capacity"
                    )
                now = self._clock()
                if (
                    self.last_attempt_at is None
                    or now - self.last_attempt_at >= self.minimum_interval_seconds
                ):
                    self.attempts += 1
                    self.reserved_tokens += reservation
                    self.last_attempt_at = now
                    allocation = {
                        "attempt": self.attempts,
                        "purpose": purpose,
                        "request_bytes": request_bytes,
                        "estimated_input_tokens": estimated_input,
                        "input_safety_margin": margin,
                        "desired_completion_tokens": desired_completion,
                        "configured_completion_tokens": completion,
                        "model_max_completion_tokens": model_max_completion,
                        "tpm_limit": self.tokens_per_minute,
                        "task_reservation_tokens": reservation,
                        "protected_future_tokens": future_reserve,
                        "reserved_task_total": self.reserved_tokens,
                        "remaining_task_budget": self.max_reserved_tokens - self.reserved_tokens,
                        "provider_reported_usage": None,
                    }
                    self.allocations.append(allocation)
                    return allocation
                wait = self.minimum_interval_seconds - (now - self.last_attempt_at)
            if self.on_wait is not None:
                self.on_wait(max(wait, 0.05), purpose)
            self._sleep(max(wait, 0.05))

    def record_response(
        self,
        allocation: dict[str, Any],
        *,
        status: int,
        headers: dict[str, Any],
        usage: dict[str, Any] | None,
    ) -> None:
        allocation["http_status"] = status
        allocation["rate_limit_headers"] = headers
        allocation["provider_reported_usage"] = usage
        limit = headers.get("x-ratelimit-limit-tokens")
        if limit is not None:
            try:
                allocation["reported_tpm_limit"] = int(limit)
            except (TypeError, ValueError):
                pass

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any
    ) -> None:
        prompt_bytes = len(str(messages).encode("utf-8"))
        request_reservation = (
            math.ceil(prompt_bytes * self.estimate_tokens_per_byte) + self.max_completion_tokens
        )
        if request_reservation > self.tokens_per_minute:
            raise ProviderConfigurationError(
                f"one Groq request reserves {request_reservation} tokens, above the observed "
                f"{self.tokens_per_minute} TPM limit"
            )
        while True:
            wait = 0.0
            with self._lock:
                if self.attempts >= self.max_attempts:
                    raise ProviderConfigurationError(
                        "the configured live inference-attempt budget is exhausted"
                    )
                if self.reserved_tokens + request_reservation > self.max_reserved_tokens:
                    raise ProviderConfigurationError(
                        "the configured task-token reservation is exhausted"
                    )
                now = self._clock()
                if (
                    self.last_attempt_at is None
                    or now - self.last_attempt_at >= self.minimum_interval_seconds
                ):
                    self.attempts += 1
                    self.reserved_tokens += request_reservation
                    self.last_attempt_at = now
                    return
                wait = self.minimum_interval_seconds - (now - self.last_attempt_at)
            self._sleep(max(wait, 0.05))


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
                    raise GeminiQuotaExceeded("Gemini local requests-per-day budget is exhausted")
                events = connection.execute(
                    "SELECT requested_at,estimated_input_tokens FROM gemini_requests "
                    "WHERE requested_at>=? ORDER BY requested_at,id",
                    (cutoff,),
                ).fetchall()
                rpm = len(events)
                tpm = sum(event[1] for event in events)
                if (
                    rpm < self.requests_per_minute
                    and tpm + estimate <= self.input_tokens_per_minute
                ):
                    # Reserve before network I/O; failures still count as attempts.
                    connection.execute(
                        "INSERT INTO gemini_requests(requested_at,quota_day,"
                        "estimated_input_tokens) "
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
                            wait_seconds = max(wait_seconds, event_time + 60 - now.timestamp())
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
    usage_ledger: GroqUsageLedger | None = None,
    task_budget: GroqTaskBudget | None = None,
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
    if selected == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ProviderConfigurationError(
                "LLM_PROVIDER=groq requires GROQ_API_KEY in the local environment"
            )
        try:
            import httpx  # noqa: F401 - dependency check for the application transport
        except ImportError as exc:
            raise ProviderConfigurationError(
                "Groq provider requires the declared 'httpx' package"
            ) from exc
        usage = usage_ledger or GroqUsageLedger()
        budget = task_budget or GroqTaskBudget(max_completion_tokens=num_predict)
        return GroqHTTPStructuredModel(
            api_key=api_key,
            model=model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            num_predict=num_predict,
            usage=usage,
            budget=budget,
        )
    if selected != "gemini":
        raise ProviderConfigurationError("LLM_PROVIDER must be 'ollama', 'gemini', or 'groq'")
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
    subschema_values = {"items", "additionalProperties", "not", "if", "then", "else", "contains"}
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
