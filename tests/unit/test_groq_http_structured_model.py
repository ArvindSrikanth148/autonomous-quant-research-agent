import json
from pathlib import Path

import pytest

from quant_agent.research.model_provider import (
    GroqHTTPStructuredModel,
    GroqProviderError,
    GroqTaskBudget,
    GroqUsageLedger,
)
from quant_agent.schemas.research_design import ResearchDesign


class _Response:
    def __init__(self, status_code=200, payload=None, raw=None):
        self.status_code = status_code
        self.headers = {"x-ratelimit-remaining-tokens": "1234"}
        self.text = raw if raw is not None else json.dumps(payload or {})
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("bad JSON")
        return self._payload


def _design_payload():
    return {
        "version": 1,
        "question": "Does the existing signal associate with future returns?",
        "hypothesis": None,
        "signal": None,
        "signal_definitions": [],
        "feature_transforms": [],
        "memory_references": [],
        "analyses": [
            {
                "template": "predictive_association",
                "parameters": [],
                "label": "association",
                "inputs": [
                    {"port": "signal", "reference": "@signal"},
                    {"port": "panel", "reference": "@dataset"},
                ],
            }
        ],
        "name": "Existing signal association",
    }


def _model(monkeypatch, tmp_path, response):
    monkeypatch.setenv("QUANT_AGENT_PROVIDER_TRACE_DIR", str(tmp_path))
    model = GroqHTTPStructuredModel(
        api_key="not-a-real-secret",
        model="openai/gpt-oss-120b",
        num_predict=65_536,
        usage=GroqUsageLedger(),
        budget=GroqTaskBudget(minimum_interval_seconds=0),
    )
    seen = {}

    def post(url, *, headers, json, timeout):
        seen.update(url=url, headers=headers, request=json, timeout=timeout)
        return response

    monkeypatch.setattr(model._httpx, "post", post)
    return model, seen


def test_groq_research_design_schema_flattens_operator_union_and_keeps_properties(
    monkeypatch, tmp_path
):
    model, seen = _model(
        monkeypatch, tmp_path, _Response(payload={"choices": [{"message": {"content": "{}"}}]})
    )
    structured = model.with_structured_output(ResearchDesign, include_raw=True)
    try:
        structured.invoke([("system", "x"), ("human", "y")])
    except Exception:
        pass
    schema = seen["request"]["response_format"]["json_schema"]["schema"]
    operator = schema["$defs"]["SignalExpression"]["properties"]["operator"]
    assert operator["type"] == ["string", "null"]
    assert {"rank", "log", "add", "mean", None}.issubset(set(operator["enum"]))
    assert "question" in schema["properties"]
    assert "analyses" in schema["properties"]
    assert "parameters" in schema["$defs"]["ResearchAnalysis"]["properties"]
    assert "source" not in schema["$defs"]["ResearchAnalysis"]["properties"]
    assert "not-a-real-secret" not in json.dumps(seen["request"])


def test_groq_http_trace_precedes_canonical_parsing_and_converts_design(monkeypatch, tmp_path):
    content = json.dumps(_design_payload())
    response = _Response(
        payload={
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        }
    )
    model, seen = _model(monkeypatch, tmp_path, response)
    result = model.with_structured_output(ResearchDesign, include_raw=True).invoke(
        [("human", "question")]
    )
    assert isinstance(result["parsed"], ResearchDesign)
    assert result["parsed"].analyses[0].source == "dataset"
    assert result["parsing_error"] is None
    assert model.usage.total_tokens == 130
    request_path = Path(tmp_path) / "request-01.json"
    response_path = Path(tmp_path) / "response-01.json"
    assert request_path.exists() and response_path.exists()
    saved = json.loads(response_path.read_text(encoding="utf-8"))
    assert saved["status"] == 200 and "raw_body" in saved
    assert "Authorization" not in request_path.read_text(encoding="utf-8")
    assert seen["timeout"] == 180 and seen["url"].endswith("/chat/completions")
    submitted_limit = seen["request"]["max_completion_tokens"]
    assert 3000 <= submitted_limit <= 4000
    allocation = json.loads((Path(tmp_path) / "allocation-01.json").read_text(encoding="utf-8"))
    assert allocation["configured_completion_tokens"] == submitted_limit
    assert allocation["purpose"] == "research_design"
    assert (
        allocation["estimated_input_tokens"] + allocation["input_safety_margin"] + submitted_limit
        <= 8000
    )


def test_groq_include_raw_false_returns_canonical_model(monkeypatch, tmp_path):
    model, _ = _model(
        monkeypatch,
        tmp_path,
        _Response(payload={"choices": [{"message": {"content": json.dumps(_design_payload())}}]}),
    )
    result = model.with_structured_output(ResearchDesign, include_raw=False).invoke(
        [("human", "question")]
    )
    assert isinstance(result, ResearchDesign)


def test_provider_design_resolves_generic_signal_alias_to_single_named_definition():
    from quant_agent.research.provider_design import provider_to_canonical

    payload = _design_payload()
    payload["signal_definitions"] = [
        {"name": "momentum_signal", "expression": {"kind": "feature", "feature": "momentum_5d"}}
    ]
    design = provider_to_canonical(payload)
    assert design.signal is None
    assert set(design.signal_definitions) == {"momentum_signal"}
    assert design.analyses[0].inputs["signal"] == "@signal:momentum_signal"


def test_provider_design_does_not_guess_between_named_signal_definitions():
    from quant_agent.research.provider_design import provider_to_canonical

    payload = _design_payload()
    payload["signal_definitions"] = [
        {"name": name, "expression": {"kind": "feature", "feature": feature}}
        for name, feature in (("momentum", "momentum_5d"), ("reversal", "reversal_3d"))
    ]
    design = provider_to_canonical(payload)
    assert design.analyses[0].inputs["signal"] == "@signal"


def test_request_aware_interpreter_allocation_and_unknown_usage_remains_unknown(
    monkeypatch, tmp_path
):
    from quant_agent.research.adaptive_research_graph import LLMResearchInterpretation

    model, seen = _model(
        monkeypatch,
        tmp_path,
        _Response(payload={"choices": [{"message": {"content": "{}"}}]}),
    )
    model.with_structured_output(LLMResearchInterpretation.model_json_schema()).invoke(
        [("system", "interpret evidence"), ("human", "evidence and history" * 300)]
    )
    allocation = json.loads((Path(tmp_path) / "allocation-01.json").read_text(encoding="utf-8"))
    assert allocation["purpose"] == "interpretation"
    assert 2000 <= allocation["configured_completion_tokens"] <= 3600
    assert allocation["provider_reported_usage"] is None
    assert model.usage.reported_usage is False


def test_large_request_gets_reduced_output_and_underfunded_request_is_rejected():
    from quant_agent.research.model_provider import ProviderConfigurationError

    budget = GroqTaskBudget(minimum_interval_seconds=0, max_reserved_tokens=75_000)
    large = {"messages": [{"content": "x" * 18_000}], "schema": {"type": "object"}}
    allocation = budget.reserve_request(
        large,
        purpose="research_design",
        desired_completion=4000,
        minimum_completion=3000,
        model_max_completion=65_536,
    )
    assert 3000 <= allocation["configured_completion_tokens"] < 4000
    too_large = {"messages": [{"content": "x" * 26_000}], "schema": {"type": "object"}}
    with pytest.raises(ProviderConfigurationError, match="minimum completion"):
        budget.reserve_request(
            too_large,
            purpose="research_design",
            desired_completion=4000,
            minimum_completion=3000,
            model_max_completion=65_536,
        )


def test_request_budget_reserves_future_interpretation_and_rejects_task_exhaustion():
    from quant_agent.research.model_provider import ProviderConfigurationError

    budget = GroqTaskBudget(
        minimum_interval_seconds=0,
        max_reserved_tokens=19_000,
        protected_future_tokens=15_000,
    )
    payload = {"messages": [{"content": "x" * 1000}]}
    with pytest.raises(ProviderConfigurationError, match="protected future interpretation"):
        budget.reserve_request(
            payload,
            purpose="research_design",
            desired_completion=4000,
            minimum_completion=3000,
            model_max_completion=65_536,
        )


@pytest.mark.parametrize("status", [400, 401, 403, 429])
def test_groq_non_success_status_is_traced_and_never_retried(monkeypatch, tmp_path, status):
    model, seen = _model(
        monkeypatch, tmp_path, _Response(status, {"error": {"message": "provider error"}})
    )
    expected = "rate-limit or quota" if status == 429 else f"HTTP {status}"
    with pytest.raises(GroqProviderError, match=expected):
        model.with_structured_output(ResearchDesign).invoke([("human", "x")])
    assert len(list(Path(tmp_path).glob("request-*.json"))) == 1
    saved = json.loads((Path(tmp_path) / "response-01.json").read_text(encoding="utf-8"))
    assert saved["status"] == status and saved["headers"]["x-ratelimit-remaining-tokens"] == "1234"


def test_groq_provider_malformed_json_and_canonical_failure_are_visible(monkeypatch, tmp_path):
    model, _ = _model(
        monkeypatch,
        tmp_path,
        _Response(payload={"choices": [{"message": {"content": "not-json"}}]}),
    )
    envelope = model.with_structured_output(ResearchDesign, include_raw=True).invoke(
        [("human", "x")]
    )
    assert envelope["parsed"] is None and envelope["parsing_error"] is not None

    model, _ = _model(
        monkeypatch,
        tmp_path / "bad",
        _Response(payload={"choices": [{"message": {"content": "{}"}}]}),
    )
    envelope = model.with_structured_output(ResearchDesign, include_raw=True).invoke(
        [("human", "x")]
    )
    assert envelope["parsed"] is None and "canonical validation" in str(envelope["parsing_error"])


def test_groq_truncated_and_missing_response_fields_stop_without_repair(monkeypatch, tmp_path):
    model, _ = _model(
        monkeypatch,
        tmp_path / "truncated",
        _Response(payload={"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}),
    )
    envelope = model.with_structured_output(ResearchDesign, include_raw=True).invoke(
        [("human", "x")]
    )
    assert "truncated" in str(envelope["parsing_error"])
    model, _ = _model(monkeypatch, tmp_path / "missing", _Response(payload={"choices": []}))
    with pytest.raises(GroqProviderError, match="omitted choices"):
        model.with_structured_output(ResearchDesign).invoke([("human", "x")])


def test_groq_transport_failure_is_recorded_before_propagation(monkeypatch, tmp_path):
    model, _ = _model(monkeypatch, tmp_path, None)

    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(model._httpx, "post", fail)
    with pytest.raises(GroqProviderError, match="transport failed"):
        model.with_structured_output(ResearchDesign).invoke([("human", "x")])
    record = json.loads((Path(tmp_path) / "response-01.json").read_text(encoding="utf-8"))
    assert record["status"] is None and "offline" in record["transport_error"]


def test_compact_interpreter_wire_schema_is_strict_and_round_trips_metric_entries(
    monkeypatch, tmp_path
):
    from quant_agent.research.adaptive_research_graph import LLMResearchInterpretation

    response_payload = {"established_findings": [{"metrics": [{"name": "mean_ic", "value": 0.25}]}]}
    model, seen = _model(
        monkeypatch,
        tmp_path,
        _Response(payload={"choices": [{"message": {"content": json.dumps(response_payload)}}]}),
    )
    result = model.with_structured_output(
        LLMResearchInterpretation.model_json_schema(), include_raw=True
    ).invoke([("human", "evidence")])
    schema = seen["request"]["response_format"]["json_schema"]["schema"]
    metrics = schema["$defs"]["_LLMInterpretationFinding"]["properties"]["metrics"]
    assert metrics["type"] == "array"
    assert "GroqMetricEntry" in schema["$defs"]
    assert result["parsed"]["established_findings"][0]["metrics"] == {"mean_ic": 0.25}

    def assert_closed_objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(node.get("properties", {}))
            for value in node.values():
                assert_closed_objects(value)
        elif isinstance(node, list):
            for value in node:
                assert_closed_objects(value)

    assert_closed_objects(schema)


def test_final_synthesis_runtime_schema_is_provider_compatible(monkeypatch, tmp_path):
    from quant_agent.research.adaptive_research_graph import (
        ResearchFinalSynthesis,
        _citation_reference_schema,
    )

    schema = _citation_reference_schema(ResearchFinalSynthesis, {"E1"})
    model, seen = _model(
        monkeypatch,
        tmp_path,
        _Response(payload={"choices": [{"message": {"content": "{}"}}]}),
    )
    model.with_structured_output(schema, include_raw=True).invoke([("human", "evidence")])
    request_schema = seen["request"]["response_format"]["json_schema"]["schema"]
    for field in (
        "evidence_refs",
        "supporting_evidence_refs",
        "contradicting_evidence_refs",
    ):
        assert field in request_schema["properties"]
        assert request_schema["properties"][field]["items"]["enum"] == ["E1"]
    preflight_dir = Path.cwd() / ".local_runs" / "phase3f6-preflight-20261206"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    (preflight_dir / "synthesis_schema.json").write_text(
        json.dumps(seen["request"]["response_format"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
