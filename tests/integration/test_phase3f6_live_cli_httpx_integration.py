"""The live CLI path exercised with HTTPX-only provider controls (never a demo mode)."""

from __future__ import annotations

import json
import json as jsonlib
import re
from pathlib import Path

from quant_agent.research import run


def _response(status: int, payload: dict) -> object:
    class Response:
        status_code = status
        headers = {"x-ratelimit-remaining-tokens": "7900"}
        text = json.dumps(payload)

        def json(self):
            return payload

    return Response()


def _research_design(*, conditional: bool = False) -> dict:
    template = "conditional_association" if conditional else "predictive_association"
    parameters = (
        [
            {"name": "group_column", "value": "volatility_state"},
            {"name": "min_observations", "value": 3},
        ]
        if conditional
        else [{"name": "min_observations", "value": 3}]
    )
    return {
        "version": 1,
        "question": (
            "Does reversal signal association differ across the existing volatility states?"
            if conditional
            else "Is the reversal signal associated with next-day returns?"
        ),
        "hypothesis": (
            "The reversal signal has different predictive association across existing "
            "volatility states."
            if conditional
            else "The reversal signal has a measurable association with next-day returns."
        ),
        "signal": {"kind": "feature", "feature": "reversal_3d"},
        "signal_definitions": [],
        "feature_transforms": [],
        "memory_references": [],
        "analyses": [
            {
                "template": template,
                "parameters": parameters,
                "label": "association",
                "inputs": [
                    {"port": "panel", "reference": "@dataset"},
                    {"port": "signal", "reference": "@signal"},
                ],
            }
        ],
        "name": "Reversal association",
    }


def _research_design_with_named_signal_alias() -> dict:
    """Model-facing shape: one named expression, analyses use the generic alias."""
    design = _research_design()
    expression = design.pop("signal")
    design["signal_definitions"] = [{"name": "reversal_signal", "expression": expression}]
    for binding in design["analyses"][0]["inputs"]:
        if binding["port"] == "signal":
            binding["reference"] = "@signal"
    return design


def _all_enums(node):
    if isinstance(node, dict):
        if isinstance(node.get("enum"), list):
            yield node["enum"]
        for value in node.values():
            yield from _all_enums(value)
    elif isinstance(node, list):
        for value in node:
            yield from _all_enums(value)


def test_actual_live_cli_runs_two_experiments_with_httpx_control(monkeypatch, tmp_path, capsys):
    root = Path.cwd()
    dataset = tmp_path / "demo_panel.csv"
    dataset.write_bytes((root / "data/demo_panel.csv").read_bytes())
    dataset.with_name("demo_panel.metadata.json").write_bytes(
        (root / "data/demo_panel.metadata.json").read_bytes()
    )
    _, meta, _ = run._load_dataset(dataset)
    first_design = _research_design_with_named_signal_alias()
    for binding in first_design["analyses"][0]["inputs"]:
        if binding["port"] == "signal":
            binding["reference"] = "@features.reversal_3d"
    queue = [
        _response(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                        "content": json.dumps(first_design)
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 200, "total_tokens": 1400},
            },
        ),
        _response(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(_research_design(conditional=True))},
                    }
                ],
                "usage": {"prompt_tokens": 1400, "completion_tokens": 250, "total_tokens": 1650},
            },
        ),
    ]
    requests: list[dict] = []
    scientific_interpretation_count = 0
    strategy_count = 0
    timeline: list[str] = []

    def post(url, *, headers, json, timeout):
        nonlocal scientific_interpretation_count, strategy_count
        requests.append(json)
        schema = json["response_format"]["json_schema"]["schema"]
        schema_name = json["response_format"]["json_schema"]["name"]
        if schema_name == "ResearchDesign":
            timeline.append("LLM1")
            response = queue.pop(0)
            assert response is not None
            return response
        human = "\n".join(item["content"] for item in json["messages"] if item["role"] == "user")
        enums = [
            enum
            for enum in _all_enums(schema)
            if enum and all(isinstance(item, str) for item in enum)
        ]
        evidence = next((item for enum in enums for item in enum if item.startswith("E")), "E1")
        if schema_name == "LLM2AScientificInterpretation":
            scientific_interpretation_count += 1
            timeline.append("LLM2A")
            payload_text = human.split("Research and experiment packet:\n", 1)[1].split("\n\nOn correction", 1)[0]
            packet = jsonlib.loads(payload_text)
            active_hypotheses = [item["hypothesis_id"] for item in packet["hypotheses"]]
            metric_refs = next((item for enum in enums for item in enum if item.startswith("E") and "." in item), None)
            uncertainties = (
                [{"question": "Does the association differ across observed volatility states?", "why_unresolved": "The current experiment did not estimate conditional associations.", "evidence_refs": [evidence]}]
                if scientific_interpretation_count == 1 else []
            )
            answer = {
                "hypothesis_assessments": [
                    {"hypothesis_id": item, "assessment": "inconclusive", "rationale": "The computed estimates address association within the tested synthetic scope only.", "evidence_refs": [evidence]}
                    for item in active_hypotheses
                ],
                "findings": [{"claim": "The experiment produced descriptive predictive-association estimates.", "evidence_refs": [evidence], "metric_refs": [metric_refs] if metric_refs else [], "limitations": ["Synthetic data; inference and generalization are limited."], "nature": "qualified_interpretation"}],
                "uncertainties": uncertainties,
                "limitations": ["The synthetic dataset does not establish real-market behavior.", "The association result alone does not establish causality or profitability."],
            }
        elif schema_name == "LLM2BResearchStrategyDecision":
            strategy_count += 1
            timeline.append("LLM2B")
            payload_text = human.split("Trusted research packet:\n", 1)[1].split("\n\nValidation feedback", 1)[0]
            packet = jsonlib.loads(payload_text)
            if strategy_count == 1:
                capabilities = {item["identifier"]: item["capability_ref"] for item in packet["available_capabilities"]}
                resources = {item["identity"]: item["resource_ref"] for item in packet["available_resources"]}
                answer = {
                    "decision": "continue",
                    "next_question": "Does reversal association vary across existing volatility states?",
                    "motivating_uncertainty_refs": [packet["interpretation"]["uncertainties"][0]["uncertainty_ref"]],
                    "motivating_evidence_refs": [evidence],
                    "relevant_limitation_refs": [packet["interpretation"]["limitations"][0]["limitation_ref"]],
                    "relevant_capability_refs": [capabilities["conditional_association"]],
                    "required_available_resource_refs": [resources["volatility_state"], resources["reversal_3d"]],
                    "expected_information": "Subgroup association summaries by the existing volatility state.",
                    "decision_rationale": "This available grouping can investigate an uncertainty left by the pooled association.",
                }
            else:
                answer = {
                    "decision": "stop",
                    "next_question": None,
                    "motivating_uncertainty_refs": [],
                    "motivating_evidence_refs": [],
                    "relevant_limitation_refs": [packet["interpretation"]["limitations"][0]["limitation_ref"]],
                    "relevant_capability_refs": [],
                    "required_available_resource_refs": [],
                    "expected_information": "The bounded session has completed its selected investigations.",
                    "decision_rationale": "The available synthetic evidence remains limited and this session has enough results for a qualified report.",
                }
        else:
            raise AssertionError(f"unexpected live schema {schema_name}")
        return _response(
            200,
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": jsonlib.dumps(answer)}}
                ],
                "usage": {"prompt_tokens": 1500, "completion_tokens": 300, "total_tokens": 1800},
            },
        )

    import httpx
    from quant_agent.research.research_lifecycle import ResearchLifecycle

    persist_interpretation = ResearchLifecycle.record_scientific_interpretation

    def record_interpretation(self, session_id, interpretation):
        timeline.append("PERSIST_LLM2A")
        return persist_interpretation(self, session_id, interpretation)

    monkeypatch.setattr(ResearchLifecycle, "record_scientific_interpretation", record_interpretation)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("GROQ_API_KEY", "mock-httpx-test-only")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    original_budget = run.GroqTaskBudget
    monkeypatch.setattr(
        run,
        "GroqTaskBudget",
        lambda **kwargs: original_budget(minimum_interval_seconds=0, **kwargs),
    )
    output = tmp_path / "live-path"
    status = run.main(
        [
            "--mode",
            "live",
            "--dataset",
            str(dataset),
            "--objective",
            "Investigate predictive usefulness and robustness of short-term signals in this "
            "dataset.",
            "--max-experiments",
            "3",
            "--provider",
            "groq",
            "--model",
            "openai/gpt-oss-120b",
            "--session-id",
            "httpx-integration-session",
            "--output-dir",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err + captured.out
    assert all(
        marker in captured.out
        for marker in ("[QUESTION]", "[HYPOTHESIS]", "[SIGNAL]", "[TEMPLATES]", "[COMPILED]", "[REFERENCE NORMALIZATION]")
    )
    assert len(requests) == 6 and scientific_interpretation_count == 2 and strategy_count == 2 and not queue
    assert timeline == ["LLM1", "LLM2A", "PERSIST_LLM2A", "LLM2B", "LLM1", "LLM2A", "PERSIST_LLM2A", "LLM2B"]
    assert all("Authorization" not in json.dumps(request) for request in requests)
    planner_requests = [
        item
        for item in requests
        if item["response_format"]["json_schema"]["name"] == "ResearchDesign"
    ]
    assert len(planner_requests) == 2
    for planner_request in planner_requests:
        system = "\n".join(
            message["content"]
            for message in planner_request["messages"]
            if message["role"] == "system"
        )
        human = "\n".join(
            message["content"]
            for message in planner_request["messages"]
            if message["role"] == "user"
        )
        dataset_payload = json.loads(human)["dataset_schema"]
        assert dataset_payload["temporal_range"] == {
            "column": "Date",
            "min": "2023-01-01T00:00:00",
            "max": "2023-05-30T00:00:00",
        }
        assert "substantive condition or comparison" in system
        assert "hypothesis" in system and "selected analyses" in system
        assert all(
            template in human
            for template in (
                "predictive_association",
                "permutation_inference",
                "conditional_association",
                "temporal_partition",
                "ic_statistics_inference",
                "compare_ic_evaluations",
            )
        )
        assert all(transform in human for transform in ("returns", "volume", "volatility"))
        assert "volatility_state" not in system
    session = json.loads((output / "session.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    interpretation_decisions = [
        item for item in session["decisions"] if item["origin"] == "interpretation"
    ]
    assert len(session["experiments"]) == 2
    assert session["experiments"][0]["execution_status"] == "succeeded"
    assert session["experiments"][1]["execution_status"] == "succeeded"
    first_planning_trace = session["experiments"][0]["planning_trace"]
    assert first_planning_trace["normalization_events"]
    assert any(
        event["original"] == "@features.reversal_3d"
        and event["canonical"] == "@signal:reversal_signal"
        for event in first_planning_trace["normalization_events"]
    )
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "- Hypothesis:" in report and "- Metrics:" in report
    assert session["experiments"][1]["trusted_operation_ids"]
    assert session["lifecycle_status"] == manifest["workflow_status"] == "stopped"
    assert manifest["inference_attempts"] == 6
    assert manifest["provider_reported_tokens"]["total"] == 10250
    assert manifest["task_budget_reservations"]
    assert all(item["configured_completion_tokens"] > 0 for item in manifest["task_budget_reservations"])
    planner_allocations = [
        item
        for item in manifest["task_budget_reservations"]
        if item["purpose"] == "research_design"
    ]
    assert len(planner_allocations) == 2
    assert planner_allocations[0]["configured_completion_tokens"] == 4000
    assert planner_allocations[1]["configured_completion_tokens"] >= 2500
    second_interpretation_user = requests[4]["messages"][-1]["content"]
    assert "conditional" in second_interpretation_user.lower()
    assert len(interpretation_decisions) == 2
    assert set(interpretation_decisions[-1]["evidence_ids"]) == set(
        session["experiments"][1]["evidence_ids"]
    )
    assert len(session["scientific_interpretations"]) == 2
    assert len(list((output / "provider_traces").glob("request-*.json"))) == 6
    assert len(list((output / "provider_traces").glob("response-*.json"))) == 6
    assert meta["rows"] == 3600
    provider_schemas = [
        {
            "invocation": index + 1,
            "schema_name": request["response_format"]["json_schema"]["name"],
            "response_format": request["response_format"],
        }
        for index, request in enumerate(requests)
    ]
    (tmp_path / "provider_schemas.json").write_text(
        json.dumps(provider_schemas, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    assert [item["schema_name"] for item in provider_schemas] == [
        "ResearchDesign", "LLM2AScientificInterpretation", "LLM2BResearchStrategyDecision",
        "ResearchDesign", "LLM2AScientificInterpretation", "LLM2BResearchStrategyDecision",
    ]


def test_actual_live_cli_finalizes_provider_schema_rejection_without_hypothesis(
    monkeypatch, tmp_path, capsys
):
    root = Path.cwd()
    dataset = tmp_path / "demo_panel.csv"
    dataset.write_bytes((root / "data/demo_panel.csv").read_bytes())
    dataset.with_name("demo_panel.metadata.json").write_bytes(
        (root / "data/demo_panel.metadata.json").read_bytes()
    )
    seen = []

    def reject(url, *, headers, json, timeout):
        seen.append(json)
        return _response(
            400, {"error": {"message": "schema rejected", "type": "invalid_request_error"}}
        )

    import httpx

    monkeypatch.setattr(httpx, "post", reject)
    monkeypatch.setenv("GROQ_API_KEY", "mock-httpx-test-only")
    original_budget = run.GroqTaskBudget
    monkeypatch.setattr(
        run,
        "GroqTaskBudget",
        lambda **kwargs: original_budget(minimum_interval_seconds=0, **kwargs),
    )
    output = tmp_path / "failed-live-path"
    status = run.main(
        [
            "--mode",
            "live",
            "--dataset",
            str(dataset),
            "--objective",
            "Investigate predictive usefulness and robustness of short-term signals in this "
            "dataset.",
            "--max-experiments",
            "2",
            "--provider",
            "groq",
            "--model",
            "openai/gpt-oss-120b",
            "--session-id",
            "httpx-schema-rejection",
            "--output-dir",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert status == 1 and "HTTP 400" in captured.out
    assert len(seen) == 1
    session = json.loads((output / "session.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    report = (output / "report.md").read_text(encoding="utf-8")
    assert session["lifecycle_status"] == manifest["workflow_status"] == "failed"
    assert not session["hypotheses"] and not session["experiments"]
    assert manifest["provider_reported_tokens"]["total"] is None
    assert "Provider-reported total tokens: unavailable" in report
    assert "No scientific conclusion is drawn" in report
    assert (output / "provider_traces/request-01.json").is_file()
    assert (output / "provider_traces/response-01.json").is_file()
