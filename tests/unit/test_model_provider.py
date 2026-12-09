from __future__ import annotations

import sys
import types
from datetime import UTC, datetime

import pytest

from quant_agent.research.model_provider import (
    GeminiQuotaExceeded,
    GeminiRequestBudget,
    GeminiStructuredOutputAdapter,
    GroqTaskBudget,
    GroqUsageLedger,
    ProviderConfigurationError,
    adapt_gemini_json_schema,
    create_chat_model,
)
from quant_agent.schemas.research_design import ResearchDesign


def test_missing_gemini_key_is_clear_and_does_not_fall_back(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ProviderConfigurationError, match="GEMINI_API_KEY"):
        create_chat_model()


def test_ollama_selection_still_uses_local_provider(monkeypatch):
    seen = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    fake = types.ModuleType("langchain_ollama")
    fake.ChatOllama = FakeOllama
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake)
    model = create_chat_model(provider="ollama", model="qwen3:4b", seed=9, num_ctx=2048)
    assert isinstance(model, FakeOllama)
    assert seen["model"] == "qwen3:4b"
    assert seen["seed"] == 9
    assert seen["num_ctx"] == 2048


def test_gemini_factory_uses_explicit_model_and_disables_retries(monkeypatch, tmp_path):
    seen = {}

    class FakeGemini:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    fake = types.ModuleType("langchain_google_genai")
    fake.ChatGoogleGenerativeAI = FakeGemini
    monkeypatch.setitem(sys.modules, "langchain_google_genai", fake)
    model = create_chat_model(
        provider="gemini", model="gemini-3.6-flash", quota_database=tmp_path / "q.sqlite"
    )
    assert isinstance(model._model, FakeGemini)
    assert seen["model"] == "gemini-3.6-flash"
    assert seen["max_retries"] == 1
    assert seen["vertexai"] is False
    assert seen["thinking_level"] == "low"
    assert len(seen["callbacks"]) == 1


def test_quota_budget_counts_attempts_and_persists(tmp_path, monkeypatch):
    fixed = datetime(2026, 12, 2, 12, tzinfo=UTC)
    monkeypatch.setattr(GeminiRequestBudget, "_now", staticmethod(lambda: fixed))
    database = tmp_path / "quota.sqlite"
    budget = GeminiRequestBudget(database, requests_per_minute=2, requests_per_day=2)
    budget.on_chat_model_start({}, [["prompt one"]])
    budget.on_chat_model_start({}, [["prompt two"]])
    restarted = GeminiRequestBudget(database, requests_per_minute=2, requests_per_day=2)
    with pytest.raises(GeminiQuotaExceeded, match="day"):
        restarted.on_chat_model_start({}, [["would be a third request"]])


def test_quota_budget_paces_sequential_requests_without_rejecting(tmp_path, monkeypatch):
    now = [datetime(2026, 12, 2, 12, tzinfo=UTC)]
    monkeypatch.setattr(GeminiRequestBudget, "_now", staticmethod(lambda: now[0]))
    sleeps = []

    def advance(seconds):
        from datetime import timedelta

        sleeps.append(seconds)
        now[0] += timedelta(seconds=seconds)

    budget = GeminiRequestBudget(
        tmp_path / "paced.sqlite",
        requests_per_minute=2,
        requests_per_day=3,
        sleeper=advance,
    )
    budget.on_chat_model_start({}, [["one"]])
    budget.on_chat_model_start({}, [["two"]])
    budget.on_chat_model_start({}, [["three"]])
    assert sleeps and sum(sleeps) >= 60
    assert sum(sleeps) < 61


def test_quota_budget_stops_after_provider_429(tmp_path, monkeypatch):
    fixed = datetime(2026, 12, 2, 12, tzinfo=UTC)
    monkeypatch.setattr(GeminiRequestBudget, "_now", staticmethod(lambda: fixed))
    budget = GeminiRequestBudget(tmp_path / "quota.sqlite")
    budget.on_chat_model_start({}, [["prompt"]])
    budget.on_llm_error(RuntimeError("HTTP 429 RESOURCE_EXHAUSTED"))
    with pytest.raises(GeminiQuotaExceeded, match="earlier today"):
        budget.on_chat_model_start({}, [["must not reach provider"]])


def test_request_budget_enforces_estimated_input_token_cap(tmp_path):
    budget = GeminiRequestBudget(tmp_path / "quota.sqlite", input_tokens_per_minute=2)
    with pytest.raises(GeminiQuotaExceeded, match="input-tokens"):
        budget.on_chat_model_start({}, [["long enough prompt"]])


def test_gemini_schema_adapter_only_removes_documented_unenforced_constraints():
    original = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "minLength": 4,
                "maxLength": 16,
                "pattern": "^[A-Za-z]+$",
                "minItems": 1,
                "maximum": 42,
            },
            "maxLength": {"type": "string", "default": "literal"},
        },
        "required": ["label"],
    }
    adapted = adapt_gemini_json_schema(original)
    assert adapted["properties"] == {"pattern": {"type": "string"}, "maxLength": {"type": "string"}}
    assert "minLength" in original["properties"]["pattern"]


def test_gemini_structured_output_revalidates_original_pydantic_schema():
    from langchain_core.runnables import RunnableLambda

    seen = {}
    payload = {
        "version": 1,
        "question": "Does the novel signal predict the declared future return target?",
        "signal": {"kind": "feature", "feature": "momentum_5d"},
        "analyses": [{"template": "predictive_association"}],
        "name": "Valid design",
    }

    class FakeModel:
        def with_structured_output(self, schema, **kwargs):
            seen["schema"] = schema
            return RunnableLambda(
                lambda _: {"raw": "provider", "parsed": payload, "parsing_error": None}
            )

    adapter = GeminiStructuredOutputAdapter(FakeModel())
    response = adapter.with_structured_output(ResearchDesign, include_raw=True).invoke({})
    assert isinstance(response["parsed"], ResearchDesign)
    assert "maxLength" not in str(seen["schema"])
    assert "SignalExpression" in str(seen["schema"])

    unwrapped = adapter.with_structured_output(ResearchDesign, include_raw=False).invoke({})
    assert isinstance(unwrapped, ResearchDesign)

    invalid_payload = dict(payload, question="too short")

    class InvalidModel(FakeModel):
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(
                lambda _: {"raw": "provider", "parsed": invalid_payload, "parsing_error": None}
            )

    invalid = (
        GeminiStructuredOutputAdapter(InvalidModel())
        .with_structured_output(ResearchDesign, include_raw=True)
        .invoke({})
    )
    assert invalid["parsed"] is None
    assert "question" in str(invalid["parsing_error"])

    with pytest.raises(Exception, match="question"):
        GeminiStructuredOutputAdapter(InvalidModel()).with_structured_output(
            ResearchDesign, include_raw=False
        ).invoke({})


def test_gemini_structured_output_propagates_provider_parsing_failure():
    from langchain_core.runnables import RunnableLambda

    failure = ValueError("provider JSON parse failed")

    class FailingModel:
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(
                lambda _: {"raw": "provider", "parsed": None, "parsing_error": failure}
            )

    raw = (
        GeminiStructuredOutputAdapter(FailingModel())
        .with_structured_output(ResearchDesign, include_raw=True)
        .invoke({})
    )
    assert raw["parsed"] is None
    assert raw["parsing_error"] is failure
    with pytest.raises(ValueError, match="provider JSON parse failed"):
        GeminiStructuredOutputAdapter(FailingModel()).with_structured_output(
            ResearchDesign, include_raw=False
        ).invoke({})


def test_groq_factory_uses_frozen_model_and_zero_retries(monkeypatch):
    from quant_agent.research.model_provider import GroqHTTPStructuredModel
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    usage = GroqUsageLedger()
    budget = GroqTaskBudget(minimum_interval_seconds=0)
    model = create_chat_model(
        provider="groq", model="openai/gpt-oss-120b", usage_ledger=usage, task_budget=budget
    )
    assert isinstance(model, GroqHTTPStructuredModel)
    assert model.model == "openai/gpt-oss-120b"
    assert model.num_predict == 1200
    assert model.usage is usage and model.budget is budget


def test_groq_budget_counts_attempts_paces_and_enforces_caps():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    budget = GroqTaskBudget(
        max_attempts=2,
        max_reserved_tokens=10_000,
        max_completion_tokens=100,
        tokens_per_minute=8000,
        minimum_interval_seconds=65,
        sleeper=sleep,
        clock=lambda: now[0],
    )
    budget.on_chat_model_start({}, [["x" * 100]])
    budget.on_chat_model_start({}, [["y" * 100]])
    assert len(sleeps) == 1 and sleeps[0] == 65
    assert budget.attempts == 2
    assert budget.reserved_tokens < 10_000
    with pytest.raises(ProviderConfigurationError, match="attempt budget"):
        budget.on_chat_model_start({}, [["third"]])


def test_groq_budget_rejects_single_request_over_observed_tpm():
    budget = GroqTaskBudget(max_completion_tokens=8000, tokens_per_minute=8000)
    with pytest.raises(ProviderConfigurationError, match="TPM limit"):
        budget.on_chat_model_start({}, [["prompt"]])


def test_gemini_schema_adapter_supports_planning_interpretation_and_synthesis_models():
    from quant_agent.research.adaptive_research_graph import (
        LLMResearchInterpretation,
        ResearchFinalSynthesis,
    )

    for schema in (ResearchDesign, LLMResearchInterpretation, ResearchFinalSynthesis):
        adapted = adapt_gemini_json_schema(schema.model_json_schema())
        assert adapted["type"] == "object"
        assert adapted["properties"]
